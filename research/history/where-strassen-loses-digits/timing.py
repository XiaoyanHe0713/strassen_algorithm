"""Measure wall-clock time of the public API and bare NumPy matrix multiplication."""
import argparse
import csv
import json
import os
import platform
import random
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import threadpoolctl

from algorithms import multiply


METHODS = {
    "numpy": lambda a, b: a @ b,
    "depth0": lambda a, b: multiply(a, b, 0),
    "depth1": lambda a, b: multiply(a, b, 1),
    "depth2": lambda a, b: multiply(a, b, 2),
    "balanced1": lambda a, b: multiply(a, b, 1, True),
    "balanced2": lambda a, b: multiply(a, b, 2, True),
}
SIZES = (128, 256, 511, 512, 768, 1024)
SEED = 30731


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def measure(out, sizes=SIZES, repeats=9):
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    order_rng = random.Random(SEED)
    rows = []
    summaries = []
    with threadpoolctl.threadpool_limits(limits=1, user_api="blas"):
        pools = threadpoolctl.threadpool_info()
        blas = [p for p in pools if p["user_api"] == "blas"]
        if not blas or any(p["num_threads"] != 1 for p in blas):
            raise RuntimeError("A verified single-thread BLAS is required for this timing protocol.")
        for n in sizes:
            a, b = (rng.uniform(-1, 1, (n, n)) for _ in range(2))
            ref = a @ b
            for f in METHODS.values():
                np.testing.assert_allclose(f(a, b), ref, rtol=1e-10, atol=1e-10)
                f(a, b)
            by_method = {key: [] for key in METHODS}
            # Batch tiny products so timestamp overhead is small. Each call allocates
            # and releases its own result, including the NumPy baseline.
            calls = 8 if n <= 256 else 1
            for trial in range(repeats):
                order = list(METHODS)
                order_rng.shuffle(order)
                for position, key in enumerate(order):
                    f = METHODS[key]
                    start = perf_counter_ns()
                    for _ in range(calls):
                        f(a, b)
                    elapsed = (perf_counter_ns() - start) / (calls * 1e6)
                    by_method[key].append(elapsed)
                    rows.append(dict(n=n, trial=trial, order=position, method=key,
                                     calls=calls, ms_per_call=elapsed))
            for key, times in by_method.items():
                q1, q3 = np.quantile(times, [0.25, 0.75])
                ratios = np.array(times) / np.array(by_method["numpy"])
                summaries.append(dict(n=n, method=key, median_ms=median(times),
                                      q1_ms=q1, q3_ms=q3, median_paired_ratio=median(ratios),
                                      q1_ratio=np.quantile(ratios, 0.25),
                                      q3_ratio=np.quantile(ratios, 0.75)))
    write_rows(out / "timing_trials.csv", rows)
    write_rows(out / "timing_summary.csv", summaries)
    # Keep machine descriptors portable and avoid writing account-specific library paths.
    for pool in pools:
        pool.pop("filepath", None)
    cpu = platform.processor()
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    meta = dict(cpu=cpu, logical_cpus=os.cpu_count(), platform=platform.platform(),
                python=platform.python_version(), numpy=np.__version__,
                threadpoolctl=threadpoolctl.__version__, pools=pools, dtype="float64",
                seed=SEED, sizes=sizes, timed_rounds=repeats, warmup_calls_per_method=2,
                clock="perf_counter_ns")
    (out / "timing_environment.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--quick", action="store_true", help="Run three rounds at n=128.")
    args = parser.parse_args()
    measure(args.out, (128,), 3) if args.quick else measure(args.out)
