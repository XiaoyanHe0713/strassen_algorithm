"""Measure the first application and traced allocations of an archived CPU recipe."""
import argparse
import json
from pathlib import Path
import time
import tracemalloc

import numpy as np
from threadpoolctl import threadpool_limits

from rankkernels import set_kernel_threads
from sweep_benchmark import FrozenRecipe


def measure(trace, profile):
    data = json.loads(profile.read_text(encoding="utf-8"))
    with np.load(trace, allow_pickle=False) as raw:
        fixed = {k: raw[k] for k in ("L", "W0", "W1", "R")}
        theta, ref = raw["theta"], raw["reference"]
    threads = data["threads"]
    set_kernel_threads(threads)
    arm = data["arms"]["joint"]["plan"]

    def make():
        return FrozenRecipe(arm, data["workspace_cap_bytes"])(fixed, theta[0], data["reuse"])

    with threadpool_limits(threads, user_api="blas"):
        start = time.perf_counter()
        exe = make()
        constructed = time.perf_counter()
        result = exe.apply(theta[0])
        first_end = time.perf_counter()
        err = float(np.linalg.norm(result - ref[0]) / np.linalg.norm(ref[0]))
        if not np.isfinite(err) or err > 1e-10:
            raise AssertionError(err)
        del exe, result
        # A separate execution keeps allocation instrumentation out of the timings.
        tracemalloc.start()
        try:
            exe = make()
            for v in theta:
                result = exe.apply(v)
                del result
            _, traced_peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
    return {
        "trace": trace.name, "profile": profile.name, "threads": threads,
        "timing_scope": "fresh process after imports and trace load, archived recipe",
        "specialize_and_prepare_seconds": constructed - start,
        "first_matvec_seconds": first_end - constructed,
        "total_to_first_result_seconds": first_end - start,
        "first_relative_l2": err,
        "modeled_array_peak_bytes": arm["planned_peak_bytes"],
        "python_numpy_traced_peak_bytes": traced_peak,
        "memory_scope": "separate replay of new Python/NumPy-tracked allocations, excluding inputs and BLAS-private memory",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rendered = json.dumps(measure(args.trace, args.profile), indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
