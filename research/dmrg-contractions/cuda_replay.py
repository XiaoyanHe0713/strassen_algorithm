"""Replay two-site DMRG traces on CUDA. Use --probe to check the device first.

The two built-in schedules are controls; --trees adds measured CPU candidates.
Every eligible single rank-seven substitution is recalibrated on the GPU.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np

LABELS = {"L": "axb", "W0": "xyip", "W1": "yzjq", "R": "czd", "theta": "bpqc"}
OUT = "aijd"
EXPR = ",".join(LABELS.values()) + "->" + OUT
TREES = [
    [[[["L", "theta"], "W0"], "W1"], "R"],
    [[["L", "W0"], "theta"], ["W1", "R"]],
]


def rank_seven(xp, a, b):
    """One materialized Strassen step over vendor GEMM, on even dimensions."""
    m, k = a.shape
    n = b.shape[1]
    if m % 2 or n % 2 or k % 2:
        raise ValueError("rank seven requires even M, K and N")
    i, j, h = m // 2, n // 2, k // 2
    aa, ab, ac, ad = a[:i, :h], a[:i, h:], a[i:, :h], a[i:, h:]
    be, bf, bg, bh = b[:h, :j], b[:h, j:], b[h:, :j], b[h:, j:]
    p1 = (aa + ad) @ (be + bh)
    p2 = (ac + ad) @ be
    p3 = aa @ (bf - bh)
    p4 = ad @ (bg - be)
    p5 = (aa + ab) @ bh
    p6 = (ac - aa) @ (be + bf)
    p7 = (ab - ad) @ (bg + bh)
    c = xp.empty((m, n), dtype=a.dtype)
    c[:i, :j], c[:i, j:] = p1 + p4 - p5 + p7, p3 + p5
    c[i:, :j], c[i:, j:] = p2 + p4, p1 - p2 + p3 + p6
    return c


class Schedule:
    def __init__(self, tree, shapes, cap):
        self.steps = []
        self.eligible = []
        self.dims = {}
        for key, axes in LABELS.items():
            for x, length in zip(axes, shapes[key], strict=True):
                if self.dims.setdefault(x, length) != length:
                    raise ValueError(f"Inconsistent extent for {x}")

        def visit(sub):
            if isinstance(sub, str):
                return sub, LABELS[sub], {sub}
            if len(sub) != 2:
                raise ValueError("Expected a binary contraction tree")
            left, la, lset = visit(sub[0])
            right, rb, rset = visit(sub[1])
            shared = "".join(x for x in la if x in rb)
            if not shared or lset & rset:
                raise ValueError("Trees must contract shared indices on disjoint subtrees")
            free_l = "".join(x for x in la if x not in shared)
            free_r = "".join(x for x in rb if x not in shared)
            lengths = lambda axes: tuple(self.dims[x] for x in axes)
            from math import prod
            m, k, n = (prod(lengths(s)) for s in (free_l, shared, free_r))
            key = len(self.steps)
            la_perm = tuple(la.index(x) for x in free_l + shared)
            rb_perm = tuple(rb.index(x) for x in shared + free_r)
            axes = free_l + free_r
            self.steps.append((left, right, la_perm, rb_perm, m, k, n, lengths(axes),
                               "theta" not in lset | rset))
            if not (m % 2 or k % 2 or n % 2):
                self.eligible.append(key)
            return key, axes, lset | rset

        last, axes, leaves = visit(tree)
        if leaves != set(LABELS) or set(axes) != set(OUT):
            raise ValueError("Tree must contain every input exactly once")
        self.final_perm = tuple(axes.index(x) for x in OUT)
        # Conservative live-byte guard including packing and rank-seven temporary
        # storage. Vendor workspace and device inputs are accounted separately.
        self.byte_guard = 8 * sum(4*(m*k + k*n + m*n)
                                  for _, _, _, _, m, k, n, _, _ in self.steps)
        if self.byte_guard > cap:
            raise MemoryError("Candidate exceeds the array workspace guard")

    def run_steps(self, xp, values, fast, static):
        for i, (left, right, lp, rp, m, k, n, shape, invariant) in enumerate(self.steps):
            if invariant != static:
                continue
            a = values[left].transpose(lp).reshape(m, k)
            b = values[right].transpose(rp).reshape(k, n)
            c = rank_seven(xp, a, b) if i == fast else a @ b
            values[i] = c.reshape(shape)

    def prepare(self, xp, operands, fast=None):
        base = {name: operands[name] for name in LABELS if name != "theta"}
        self.run_steps(xp, base, fast, True)

        def apply(theta):
            values = dict(base, theta=theta)
            self.run_steps(xp, values, fast, False)
            return xp.ascontiguousarray(values[len(self.steps)-1].transpose(self.final_perm))
        return apply


def run(args):
    import cupy as cp
    import cuquantum
    from cuquantum.tensornet import Network

    sync = cp.cuda.get_current_stream().synchronize
    gpu = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"]
    report = {"device": gpu.decode() if isinstance(gpu, bytes) else str(gpu),
              "cupy": cp.__version__, "cuquantum": cuquantum.__version__}
    if args.probe:
        return report
    if args.trace is None:
        raise ValueError("Provide a trace or use --probe")
    with np.load(args.trace, allow_pickle=False) as source:
        host = {k: source[k] for k in LABELS}
        expected = source["reference"]
    if any(a.dtype != np.float64 for a in host.values()):
        raise ValueError("Expected FP64 inputs")
    count = len(host["theta"])
    if not count or len(expected) != count:
        raise ValueError("No matching reference vectors")
    states = host.pop("theta")
    start = time.perf_counter()
    fixed = {k: cp.asarray(v) for k, v in host.items()}
    device_states = cp.asarray(states)
    sync()
    report["initial_upload_seconds"] = time.perf_counter() - start
    shapes = {k: v.shape for k, v in fixed.items()} | {"theta": states[0].shape}
    sidecar = args.trace.with_suffix(".json")
    meta = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else {}
    reuse = args.reuse or meta.get("matvec_count", count)
    cap = args.workspace_mib * 2**20
    trials = []

    def measure(label, apply, setup, extra):
        errs = []
        for i in range(count):
            got = cp.asnumpy(apply(device_states[i]))
            err = float(np.linalg.norm(got-expected[i]) / max(np.linalg.norm(expected[i]), 1e-300))
            if not np.isfinite(err) or err > 1e-10:
                raise ArithmeticError((label, i, err))
            errs.append(err)
        samples = []
        transfers = []
        for _ in range(args.rounds):
            sync()
            tick = time.perf_counter()
            for theta in device_states:
                apply(theta)
            sync()
            samples.append((time.perf_counter()-tick)/count)
            tick = time.perf_counter()
            for theta in states:
                cp.asnumpy(apply(cp.asarray(theta)))
            sync()
            transfers.append((time.perf_counter()-tick)/count)
        midpoint = statistics.median(samples)
        trials.append(dict(method=label, setup_seconds=setup, on_device_seconds=samples,
                           host_vector_roundtrip_seconds=transfers, max_relative_l2=max(errs),
                           amortized_on_device_seconds=midpoint+setup/reuse, **extra))

    trees = list(TREES)
    if args.all_trees:
        from planner import named, trees as connected_trees
        trees.extend(named(t) for t in connected_trees())
    if args.trees:
        trees.extend(json.loads(args.trees.read_text(encoding="utf-8")))
    seen = set()
    for tree in trees:
        ident = json.dumps(tree, separators=(",", ":"))
        if ident in seen:
            continue
        seen.add(ident)
        try:
            schedule = Schedule(tree, shapes, cap)
        except MemoryError:
            trials.append({"tree": tree, "status": "exceeds array workspace guard"})
            continue
        for fast in [None] + schedule.eligible:
            sync()
            tick = time.perf_counter()
            apply = schedule.prepare(cp, fixed, fast)
            sync()
            measure("CuPy GEMM" if fast is None else "CuPy one rank-seven node",
                    apply, time.perf_counter()-tick, {"tree": tree, "rank_seven_node": fast})
    theta_buffer = device_states[0].copy()
    sync()
    tick = time.perf_counter()
    with Network(EXPR, *fixed.values(), theta_buffer, options={"memory_limit": cap}) as network:
        network.contract_path()
        network.autotune(iterations=3)
        sync()
        setup = time.perf_counter()-tick

        def vendor_apply(theta):
            cp.copyto(theta_buffer, theta)
            return network.contract()

        measure("cuTensorNet optimized network", vendor_apply, setup, {})
    report.update(trace=args.trace.name, observed_or_requested_reuse=reuse,
                  vectors=count, workspace_mib=args.workspace_mib, trials=trials)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("trace", nargs="?", type=Path)
    cli.add_argument("--probe", action="store_true")
    cli.add_argument("--trees", type=Path, help="JSON list of nested binary trees with string leaves")
    cli.add_argument("--all-trees", action="store_true", help="Recalibrate all 57 connected trees under the array workspace guard")
    cli.add_argument("--reuse", type=int)
    cli.add_argument("--workspace-mib", type=int, default=512)
    cli.add_argument("--rounds", type=int, default=7)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if args.rounds < 1 or args.workspace_mib < 1 or (args.reuse is not None and args.reuse < 1):
        cli.error("Round count, reuse and workspace must be positive")
    try:
        result = run(args)
    except ImportError as exc:
        cli.exit(2, f"CUDA replay requires CuPy and NVIDIA cuQuantum Python: {exc}\n")
    rendered = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(rendered+"\n", encoding="utf-8")
    print(rendered)
