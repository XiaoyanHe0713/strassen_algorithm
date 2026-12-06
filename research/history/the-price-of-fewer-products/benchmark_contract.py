"""Time alternative storage layouts and backends for a six-index contraction."""
import argparse
import csv
from functools import partial
import json
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from contract import contract, pack


# Axis order I,J,S,T,K,L. Each non-square case is a cyclic rectangular base
# with 128-by-128 leaf blocks; every single and mixed word divides exactly.
CASES = {
    "wide": ((16, 16, 16, 16, 24, 16), "A", "AS"),
    "deep": ((16, 16, 24, 16, 16, 16), "B", "BS"),
    "tall": ((24, 16, 16, 16, 16, 16), "C", "CS"),
    "square": ((16, 16, 16, 16, 16, 16), "S", "SS"),
}
EQUATION = "isjt,sktl->ijkl"


def native_raw(x, y, word):
    from systems import Runner
    matrices = pack(x, y)
    return Runner(matrices.left, matrices.right, word).run().reshape(matrices.output_shape)


def native_prepared(matrices, word):
    from systems import Runner
    runner = Runner(matrices.left, matrices.right, word)
    return lambda: runner.run().reshape(matrices.output_shape)


def timed(operation, batch):
    start = perf_counter_ns()
    for _ in range(batch):
        result = operation()
        del result
    return (perf_counter_ns() - start) / (batch * 1e6)


def operations(x, y, single, mixed, native):
    matrices = pack(x, y)
    shape = matrices.output_shape
    out = np.empty(shape)
    out_matrix = out.reshape(matrices.left.shape[0], matrices.right.shape[1])
    calls = {
        "pack": (partial(pack, x, y), 32),
        "einsum_direct": (partial(np.einsum, EQUATION, x, y, order="C", optimize=False), 1),
        "einsum_optimized": (partial(np.einsum, EQUATION, x, y, order="C", optimize=True), 3),
        "blas_raw": (partial(contract, x, y), 3),
        "blas_prepared": (matrices.run, 3),
        "blas_prepared_out": (lambda: np.matmul(matrices.left, matrices.right,
                                                 out=out_matrix).reshape(shape), 3),
    }
    for label, word in (("single", single), ("two_levels", mixed)):
        calls["python_raw_" + label] = (partial(contract, x, y, word), 3)
        calls["python_prepared_" + label] = (partial(matrices.run, word), 3)
        if native:
            calls["native_raw_" + label] = (partial(native_raw, x, y, word), 3)
            calls["native_prepared_" + label] = (native_prepared(matrices, word), 3)
    return calls


def write_rows(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def study(rounds, seed, output, native):
    rng = np.random.default_rng(seed)
    rows = []
    for case, (axes, single, mixed) in CASES.items():
        i, j, s, t, k, l = axes
        for rep in range(-1, rounds):  # One complete, unrecorded warm-up round.
            x = rng.standard_normal((i, s, j, t))
            y = rng.standard_normal((s, k, t, l))
            # Both layouts represent identical tensors with the same logical axes.
            layouts = {"interleaved": (x, y),
                       "grouped": (x.swapaxes(1, 2).copy().swapaxes(1, 2),
                                   y.swapaxes(1, 2).copy().swapaxes(1, 2))}
            reference = np.einsum(EQUATION, x, y, order="C", optimize=False)
            reference_norm = np.linalg.norm(reference.ravel())
            candidates = []
            for layout, (left, right) in layouts.items():
                for method, (op, batch) in operations(left, right, single, mixed, native).items():
                    candidates.append((layout, method, op, batch))
            for position in rng.permutation(len(candidates)):
                layout, method, call, batch = candidates[position]
                milliseconds = timed(call, batch)
                if rep < 0:
                    continue
                relative_error = ""
                if method != "pack":
                    result = call()
                    relative_error = np.linalg.norm((result - reference).ravel()) / reference_norm
                    if result.shape != reference.shape or not (0 <= relative_error < 1e-12):
                        raise ValueError(f"{case} {layout} {method}: error {relative_error}")
                rows.append(dict(case=case, layout=layout, round=rep, method=method,
                                 calls_per_sample=batch, milliseconds=milliseconds,
                                 relative_frobenius=relative_error))
    output.mkdir(parents=True, exist_ok=True)
    write_rows(output / "contract_trials.csv", rows)
    summary = []
    for case, layout, method in dict.fromkeys((r["case"], r["layout"], r["method"]) for r in rows):
        selected = [r for r in rows if (r["case"], r["layout"], r["method"]) == (case, layout, method)]
        times = np.array([r["milliseconds"] for r in selected])
        errors = [r["relative_frobenius"] for r in selected if r["relative_frobenius"] != ""]
        summary.append(dict(case=case, layout=layout, method=method, rounds=len(times),
                            q25_ms=np.quantile(times, .25), median_ms=np.median(times),
                            q75_ms=np.quantile(times, .75), max_relative=max(errors) if errors else ""))
    write_rows(output / "contract_summary.csv", summary)
    pools = [{k: pool.get(k) for k in ("internal_api", "prefix", "version", "num_threads",
                                        "architecture", "threading_layer")} for pool in threadpool_info()]
    metadata = dict(seed=seed, rounds=rounds, python=platform.python_version(), system=platform.platform(),
                    cpu=platform.processor(), numpy=np.__version__, threadpools=pools, native=native,
                    cases=CASES, axis_order="I,J,S,T,K,L", equation=EQUATION,
                    method="fresh standard normal float64 inputs per paired round, shuffled methods and layouts;"
                           " same values across layouts; one unrecorded warmup round per shape;"
                           " FLOP-independent checks outside timing; times include output allocation"
                           " except native_prepared and blas_prepared_out")
    (output / "contract_metadata.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--seed", type=int, default=2045331)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("results"))
    parser.add_argument("--native", action="store_true", help="use a built systems.Runner")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    with threadpool_limits(1):
        study(args.rounds, args.seed, args.output, args.native)
