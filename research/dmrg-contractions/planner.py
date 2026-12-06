"""Contraction trees for a real two-site DMRG effective Hamiltonian.

A leaf is a one-bit mask. An internal mask identifies the union of its leaves.
Every contracted label occurs exactly twice and every output label occurs once.
All algorithm-managed arrays, including packed operands, count toward the cap;
input data and BLAS-private storage are excluded.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import prod

import numpy as np

NAMES = ("L", "W0", "W1", "R", "theta")
LABELS = ("axb", "xyip", "yzjq", "czd", "bpqc")
OUTPUT = "aijd"
ALL = 31
THETA = 16
LEAVES = dict(zip((1, 2, 4, 8, 16), LABELS))


@lru_cache(None)
def boundary(mask):
    inside = "".join(s for bit, s in LEAVES.items() if bit & mask)
    outside = OUTPUT + "".join(s for bit, s in LEAVES.items() if not bit & mask)
    return frozenset(inside).intersection(outside)


@lru_cache(None)
def trees(mask=ALL):
    """Canonical unordered binary trees, excluding outer products."""
    if mask in LEAVES:
        return (mask,)
    result = []
    left = (mask - 1) & mask
    while left:
        right = mask ^ left
        if left < right and boundary(left) & boundary(right):
            for a, b in product(trees(left), trees(right)):
                result.append((a, b))
        left = (left - 1) & mask
    return tuple(result)


def named(tree):
    if isinstance(tree, int):
        return NAMES[tree.bit_length() - 1]
    return [named(t) for t in tree]


def leaf_shapes(ops):
    dims, layout = {}, {}
    for bit, name, labels in zip(LEAVES, NAMES, LABELS):
        a = np.asarray(ops[name])
        if a.ndim != len(labels) or a.dtype != np.float64:
            raise ValueError(f"{name} requires a real float64 tensor with axes {labels}")
        for label, size in zip(labels, a.shape):
            if size <= 0 or dims.setdefault(label, size) != size:
                raise ValueError(f"inconsistent or empty index {label}")
        layout[bit] = physical_order(a, labels)
    return dims, layout


def count(labels, dims):
    return prod(dims[x] for x in labels)


@dataclass(frozen=True)
class Matrix:
    labels: str
    row: str
    col: str
    access: str   # C, F (transposed GEMM operand), P (explicit contiguous copy)
    shape: tuple

    @property
    def nbytes(self):
        return 8 * prod(self.shape)

    def view(self, operand):
        reverse = self.access == "F"
        wanted = self.col + self.row if reverse else self.row + self.col
        arr = operand.transpose(tuple(self.labels.index(x) for x in wanted))
        arr = np.ascontiguousarray(arr)
        if reverse:
            return arr.reshape(self.shape[::-1]).T
        return arr.reshape(self.shape)


def matrix(labels, layout, row, col, dims):
    def nontrivial(order):
        return "".join(x for x in order if dims[x] > 1)
    actual = nontrivial(layout)
    if layout and actual == nontrivial(row + col):
        access = "C"
    elif layout and actual == nontrivial(col + row):
        access = "F"
    else:
        access = "P"
    return Matrix(labels, row, col, access, (count(row, dims), count(col, dims)))


@dataclass(frozen=True)
class Step:
    mask: int
    left: int
    right: int
    a: Matrix
    b: Matrix
    out: str
    out_shape: tuple

    @property
    def shape(self):
        return (self.a.shape[0], self.a.shape[1], self.b.shape[1])

    @property
    def nbytes(self):
        return 8 * prod(self.out_shape)


def variants(tree, dims, storage):
    """Try both GEMM orientations at every internal node and both inner orders.

    Free axes retain their producer order. The contracted group follows either
    the left or the right producer. Equivalent recipes are emitted once.
    """
    def visit(t):
        if isinstance(t, int):
            return [(t, LEAVES[t], storage[t], ())]
        recipes = {}
        for u, v in product(visit(t[0]), visit(t[1])):
            for (li, ls, lm, lp), (ri, rs, rm, rp) in ((u, v), (v, u)):
                common = set(ls) & set(rs)
                lf = "".join(x for x in ls if x not in common)
                rf = "".join(x for x in rs if x not in common)
                orders = dict.fromkeys("".join(x for x in labels if x in common)
                                       for labels in (ls, rs))
                for inner in orders:
                    a = matrix(ls, lm, lf, inner, dims)
                    b = matrix(rs, rm, inner, rf, dims)
                    out = lf + rf
                    s = Step(li | ri, li, ri, a, b, out, tuple(dims[x] for x in out))
                    steps = lp + rp + (s,)
                    recipes[steps] = (s.mask, out, out, steps)
        return tuple(recipes.values())
    return (steps for _, _, _, steps in visit(tree))


def cache_choices(steps):
    constants = [s.mask for s in steps if not s.mask & THETA]
    for switches in product((False, True), repeat=len(constants)):
        caches = tuple(mask for mask, on in zip(constants, switches) if on)
        # A cached subexpression has only one parent, so keeping its cached
        # descendants is redundant during repeated applications.
        if all((a & b) == 0 for i, a in enumerate(caches) for b in caches[i + 1:]):
            yield caches


def partition(steps, caches):
    setup = tuple(s for s in steps if any(s.mask & m == s.mask for m in caches))
    apply = tuple(s for s in steps if s not in setup)
    return setup, apply


def rank_available(step):
    return min(step.shape) >= 2 and all(k % 2 == 0 for k in step.shape)


def rank_workspace(step):
    from rankkernels import rank7_workspace
    return rank7_workspace(*step.shape)


def node_temp(step, fast, packed=frozenset()):
    # P allocates before GEMM. The rank backend accepts C operands, so F gets
    # an explicit copy in the executor; its workspace excludes both copies.
    def need(a):
        return a.nbytes if a.access == "P" or (fast and a.access == "F") else 0
    return sum(need(a) for bit, a in ((step.left, step.a), (step.right, step.b))
               if bit not in packed) + (rank_workspace(step) if fast else 0)


def packable(run, caches, fast):
    items = {}
    for step in run:
        for bit, mat in ((step.left,step.a),(step.right,step.b)):
            persistent = (bit in LEAVES and bit != THETA) or bit in caches
            if persistent and (mat.access == "P" or (step.mask in fast and mat.access == "F")):
                items[bit] = mat
    return items


def footprint(steps, caches, fast, packed=()):
    setup, run = partition(steps, caches)
    live, peak = {}, 0
    for applying, seq in ((False,setup),(True,run)):
        if applying:
            persistent = packable(run, caches, fast)
            for bit in packed:
                live[-bit] = persistent[bit].nbytes
            peak = max(peak, sum(live.values()))
        for step in seq:
            scratch = node_temp(step, step.mask in fast, packed if applying else ())
            peak = max(peak, sum(live.values()) + step.nbytes + scratch)
            live[step.mask] = step.nbytes
            for bit in (step.left, step.right):
                if bit not in caches:
                    live.pop(bit, None)
    if steps[-1].out != OUTPUT:
        peak = max(peak, sum(live.values()) + steps[-1].nbytes)
    return peak


class Costs:
    """Empirical GEMM and streaming-copy costs, with explicit unprofiled priors."""
    def __init__(self, gflops=30., bandwidth_gbs=14., dispatch_s=3.e-6):
        self.gflops = gflops
        self.bandwidth_gbs = bandwidth_gbs
        self.dispatch_s = dispatch_s
        self.kernels = {}

    def copy(self, nbytes):
        return nbytes / (self.bandwidth_gbs * 1.e9)

    def node(self, step, fast=False):
        m, k, n = step.shape
        a, b = step.a.access, step.b.access
        flags = ("C" if a == "P" or fast else a, "C" if b == "P" or fast else b)
        key = (m, k, n, *flags, fast)
        if fast and key not in self.kernels:
            return float("inf")
        gemm = self.kernels.get(key, 2.*m*k*n / (1.e9*self.gflops))
        copies = sum(mat.nbytes for mat in (step.a, step.b)
                     if mat.access == "P" or (fast and mat.access == "F"))
        return self.dispatch_s + gemm + self.copy(copies)


@dataclass(frozen=True)
class Plan:
    tree: tuple
    steps: tuple
    caches: tuple
    fast: tuple
    packed: tuple
    setup_s: float
    apply_s: float
    peak: int

    def score(self, reuse):
        return self.setup_s + reuse*self.apply_s

    def describe(self):
        return {"tree": named(self.tree), "cached_masks": list(self.caches),
                "rank7_masks": list(self.fast), "prepacked_input_masks": list(self.packed),
                "planned_peak_bytes": self.peak,
                "predicted_setup_s": self.setup_s, "predicted_apply_s": self.apply_s,
                "steps": [{"mask": s.mask, "left": s.left, "right": s.right,
                           "left_axes": s.a.labels, "right_axes": s.b.labels,
                           "left_matrix_axes": [s.a.row,s.a.col],
                           "right_matrix_axes": [s.b.row,s.b.col],
                           "matrix_access": [s.a.access, s.b.access],
                           "gemm_mkn": list(s.shape), "output_axes": s.out}
                          for s in self.steps]}


@dataclass(frozen=True)
class Candidate:
    tree: tuple
    steps: tuple
    caches: tuple


def candidates(ops, workspace_bytes):
    dims, layout = leaf_shapes(ops)
    total, best = 0, []
    for tree in trees():
        for steps in variants(tree, dims, layout):
            for caches in cache_choices(steps):
                total += 1
                if footprint(steps, caches, ()) <= workspace_bytes:
                    best.append(Candidate(tree, steps, caches))
    return best, total


def evaluate(cand, reuse, cap, costs, allow_rank7, require_dynamic_rank7=False):
    step_costs = [costs.node(s) for s in cand.steps]
    ranked = {}
    if allow_rank7:
        for i, s in enumerate(cand.steps):
            if rank_available(s):
                t = costs.node(s, True)
                if t < float("inf"):
                    ranked[i] = t
    # Enumerate measured kernel choices, including ones that become viable
    # only after packing an invariant operand once per solve.
    best = None
    for switches in product((False, True), repeat=len(ranked)):
        selected = {i for i, on in zip(ranked, switches) if on}
        masks = tuple(cand.steps[i].mask for i in sorted(selected))
        if require_dynamic_rank7 and not any(mask & THETA for mask in masks):
            continue
        peak0 = footprint(cand.steps, cand.caches, masks)
        if peak0 > cap:
            continue
        setup, run = 0., 0.
        for i, s in enumerate(cand.steps):
            duration = ranked[i] if i in selected else step_costs[i]
            if any(s.mask & m == s.mask for m in cand.caches):
                setup += duration
            else:
                run += duration
        if cand.steps[-1].out != OUTPUT:
            run += costs.copy(cand.steps[-1].nbytes)
        stages = partition(cand.steps, cand.caches)[1]
        eligible = packable(stages,cand.caches,masks)
        for use in product((False,True), repeat=len(eligible)):
            packed = tuple(bit for bit, flag in zip(eligible,use) if flag)
            peak = footprint(cand.steps,cand.caches,masks,packed) if packed else peak0
            if peak > cap:
                continue
            copy_s = sum(costs.copy(eligible[bit].nbytes) for bit in packed)
            p = Plan(cand.tree, cand.steps, cand.caches, masks, packed, setup+copy_s, run-copy_s, peak)
            if best is None or (p.score(reuse),peak) < (best.score(reuse),best.peak):
                best = p
    return best


def choose(pool, reuse, cap, costs, allow_rank7=False, tree=None, require_dynamic_rank7=False):
    if reuse <= 0:
        raise ValueError("reuse must be positive")
    best = None
    for c in pool:
        if tree is not None and c.tree != tree:
            continue
        p = evaluate(c, reuse, cap, costs, allow_rank7, require_dynamic_rank7)
        if p is not None and (best is None or (p.score(reuse),p.peak) < (best.score(reuse),best.peak)):
            best = p
    if best is None:
        if require_dynamic_rank7:
            raise ValueError("no feasible schedule has a calibrated dynamic rank-7 node")
        raise MemoryError("no connected contraction schedule fits the workspace cap")
    return best


def select_plan(operands, reuse, workspace_bytes, allow_rank7=False, costs=None):
    pool, _ = candidates(operands, workspace_bytes)
    return choose(pool, reuse, workspace_bytes, costs or Costs(), allow_rank7)


class PreparedPlan:
    """Hold constant intermediates for one local solve; apply to new trial vectors."""
    def __init__(self, plan, operands, workspace_bytes):
        if plan.peak > workspace_bytes:
            raise MemoryError("plan exceeds workspace cap")
        dims, layout = leaf_shapes(operands)
        for step in plan.steps:
            for bit, mat in ((step.left, step.a), (step.right, step.b)):
                if mat.shape != (count(mat.row,dims),count(mat.col,dims)):
                    raise ValueError("incompatible tensor dimensions")
                if bit in LEAVES and matrix(mat.labels, layout[bit], mat.row, mat.col, dims) != mat:
                    raise ValueError("tensor storage layout differs from calibrated plan")
        self.plan = plan
        self.cap = workspace_bytes
        self.theta_shape = operands["theta"].shape
        self.theta_layout = layout[THETA]
        self.base = {bit: np.asarray(operands[name]) for bit, name in zip(LEAVES,NAMES) if bit != THETA}
        self.packed = {}
        setup, self.run = partition(plan.steps, plan.caches)
        self._execute(setup, self.base, plan.caches)
        eligible = packable(self.run,plan.caches,plan.fast)
        for bit in plan.packed:
            self.packed[bit] = np.ascontiguousarray(eligible[bit].view(self.base[bit]))

    def _execute(self, steps, values, keep):
        for s in steps:
            a = self.packed[s.left] if s.left in self.packed else s.a.view(values[s.left])
            b = self.packed[s.right] if s.right in self.packed else s.b.view(values[s.right])
            if s.mask in self.plan.fast:
                from rankkernels import rank7
                out = rank7(np.ascontiguousarray(a), np.ascontiguousarray(b))
            else:
                out = a @ b
            values[s.mask] = out.reshape(s.out_shape)
            del a, b, out
            for bit in (s.left, s.right):
                if bit not in LEAVES and bit not in keep:
                    del values[bit]

    def apply(self, theta):
        if theta.shape != self.theta_shape or theta.dtype != np.float64:
            raise ValueError("trial vector must match the initial shape and float64 dtype")
        # Different striding changes the memory predicted for pack operations.
        if physical_order(theta, LEAVES[THETA]) != self.theta_layout:
            raise ValueError("trial vector storage layout differs from the plan")
        values = dict(self.base)
        values[THETA] = theta
        self._execute(self.run, values, self.plan.caches)
        last = self.plan.steps[-1].out
        return np.ascontiguousarray(values[ALL].transpose(tuple(last.index(x) for x in OUTPUT)))


def physical_order(a, labels):
    order = sorted(range(a.ndim), key=lambda i: -a.strides[i])
    stride = a.itemsize
    for i in reversed(order):
        if a.shape[i] != 1:
            if a.strides[i] != stride:
                return ""
            stride *= a.shape[i]
    return "".join(labels[i] for i in order)
