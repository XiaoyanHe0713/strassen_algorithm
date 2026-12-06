"""Binary64 check at 6x6 for 864,000 canonical pairing representatives.

For each representative, use the input/output orders in blockgap.py and accumulate
each leaf in the order h=0,1,2. Test two schedules: unscaled, and with the integer
shifts obtained by rounding one Karp potential for the supplied nominal exponents.
Compute componentwise errors and ties against the exact products of the stored inputs.

Usage: float6.py INPUT.json L [draws]      INPUT.json = {"la": 6x6, "lb": 6x6} exponents in units of L bits
       float6.py seed9002 L [draws]
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import json
import math
import sys
from fractions import Fraction as F
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blockgap import LEFT, OUT, RIGHT
from embed6 import pairings
from probe import Sampler

N = 3


def karp(S, la, lb, rho, kap, gam):
    """(excess, node potentials x) per route; with x the gauge satisfies  c + x_u - x_v <= excess  on every ghost."""
    sp, V = S.sp, S.V
    m = (la[:, :, None] + lb[None, :, :]).max(axis=1)
    oi = rho[:, sp[:, 0], sp[:, 2]]; oj = gam[:, sp[:, 1], sp[:, 3]]
    p = rho[:, sp[:, 4], sp[:, 2]]; q = gam[:, sp[:, 7], sp[:, 3]]
    k = kap[:, sp[:, 5], sp[:, 8]]; l = kap[:, sp[:, 6], sp[:, 8]]
    c = la[p, k] + lb[l, q] - m[oi, oj]
    Wd = np.full((len(rho), V * V), -np.inf)
    Wd[:, S.eids] = np.maximum.reduceat(c, S.starts, axis=1)
    W = Wd.reshape(-1, V, V)
    Fs = [np.zeros((len(rho), V))]
    for _ in range(V):
        Fs.append((Fs[-1][:, :, None] + W).max(axis=1))
    ratios = np.stack([(Fs[V] - Fs[kk]) / (V - kk) for kk in range(V)], axis=0)
    lam = np.maximum(ratios.min(axis=0).max(axis=1), 0.0)
    y = np.max(np.stack([Fs[kk] - kk * lam[:, None] for kk in range(V)], axis=0), axis=0)
    return lam, -y


def blk(M, I, J):
    return M[:, N*I:N*I+N, N*J:N*J+N]


def form(M, terms):
    (I, J), s = terms[0]
    acc = blk(M, I, J).copy() if s > 0 else -blk(M, I, J)
    for (I, J), s in terms[1:]:
        acc = acc + blk(M, I, J) if s > 0 else acc - blk(M, I, J)
    return acc


def leaf(X, Y):
    acc = X[:, :, 0, None] * Y[:, None, 0, :]
    for h in range(1, N):
        acc = acc + X[:, :, h, None] * Y[:, None, h, :]
    return acc


def strassen(Ap, Bp):
    prods = [leaf(form(Ap, lt), form(Bp, rt)) for lt, rt in zip(LEFT, RIGHT)]
    Cp = np.empty_like(Ap)
    for (I, J), terms in OUT.items():
        t, s = terms[0]
        acc = prods[t].copy() if s > 0 else -prods[t]
        for t, s in terms[1:]:
            acc = acc + prods[t] if s > 0 else acc - prods[t]
        Cp[:, N*I:N*I+N, N*J:N*J+N] = acc
    return Cp


def run_routes(A, B, rho, kap, gam, Rs, Ss, Ts):
    rows = rho.reshape(len(rho), 6); inner = kap.reshape(len(kap), 6); cols = gam.reshape(len(gam), 6)
    Ap = A[rows[:, :, None], inner[:, None, :]]; Bp = B[inner[:, :, None], cols[:, None, :]]
    Ap = np.ldexp(Ap, Rs[:, :, None] + Ts[:, None, :]); Bp = np.ldexp(Bp, Ss[:, None, :] - Ts[:, :, None])
    Cp = np.ldexp(strassen(Ap, Bp), -Rs[:, :, None] - Ss[:, None, :])
    C = np.empty_like(Cp)
    C[np.arange(len(rho))[:, None, None], rows[:, :, None], cols[:, None, :]] = Cp
    return C


class ExactReference:
    def __init__(self, A, B):
        a = np.array([[F(float(x)) for x in row] for row in A], dtype=object)
        b = np.array([[F(float(x)) for x in row] for row in B], dtype=object)
        self.target = a @ b
        self.weight = abs(a) @ abs(b)
        if np.any(self.weight == 0):
            raise ValueError("The dense experiment requires positive componentwise denominators.")
        # These binary64 copies only select a trial incumbent. All comparisons below
        # use the exact target and weight, including comparisons between tied proxies.
        self.approx_target = self.target.astype(float)
        self.approx_weight = self.weight.astype(float)

    def score(self, C):
        return max(abs(F(float(x)) - t) / g
                   for x, t, g in zip(C.flat, self.target.flat, self.weight.flat))

    def trial(self, matrices):
        proxy = np.abs(matrices - self.approx_target) / self.approx_weight
        return matrices[np.argmin(proxy.max(axis=(1, 2)))]

    def bounds(self, threshold):
        """Inward binary64 endpoints for |C - target| <= (or <) threshold * weight."""
        closed_lo, closed_hi, open_lo, open_hi = (
            np.empty(self.target.shape) for _ in range(4))
        for ij in np.ndindex(self.target.shape):
            center = self.target[ij]
            radius = threshold * self.weight[ij]
            lo, hi = center - radius, center + radius
            left, right = float(lo), float(hi)
            left_exact, right_exact = F(left), F(right)
            closed_lo[ij] = math.nextafter(left, math.inf) if left_exact < lo else left
            open_lo[ij] = math.nextafter(left, math.inf) if left_exact <= lo else left
            closed_hi[ij] = math.nextafter(right, -math.inf) if right_exact > hi else right
            open_hi[ij] = math.nextafter(right, -math.inf) if right_exact >= hi else right
        return closed_lo, closed_hi, open_lo, open_hi


def inside(matrices, lower, upper):
    return ((matrices >= lower) & (matrices <= upper)).all(axis=(1, 2))


class BestSchedule:
    def __init__(self, reference):
        self.reference = reference
        self.value = None
        self.count = 0
        self.first = self.excess = None

    def update(self, matrices, start, excess):
        if not np.isfinite(matrices).all():
            raise ArithmeticError("A tested schedule produced a nonfinite binary64 result.")
        candidates = matrices if self.value is None else matrices[inside(matrices, *self.open)]
        while len(candidates):
            # Each trial after the first strictly improves the exact incumbent.
            self.value = self.reference.score(self.reference.trial(candidates))
            closed_lo, closed_hi, open_lo, open_hi = self.reference.bounds(self.value)
            self.closed = closed_lo, closed_hi
            self.open = open_lo, open_hi
            self.count = 0
            candidates = candidates[inside(candidates, *self.open)]
        # Any equal score must lie in the closed box, and every strict improvement
        # was exhausted above. This also counts ties spanning enumeration batches.
        ties = np.flatnonzero(inside(matrices, *self.closed))
        if len(ties):
            if self.count == 0:
                self.first = start + int(ties[0])
                self.excess = float(excess[ties[0]])
            self.count += len(ties)


def draw_inputs(g, la, lb, L):
    def draw(levels):
        signs = g.choice([-1.0, 1.0], (6, 6))
        mantissas = g.uniform(1, 2, (6, 6))
        exponents = np.rint(L * (levels - levels.max())).astype(int)
        return signs * np.ldexp(mantissas, exponents)
    return draw(la), draw(lb)


def classical_product(A, B):
    classical = np.zeros((6, 6))
    for h in range(6):
        classical = classical + A[:, h, None] * B[None, h, :]
    return classical


if __name__ == "__main__":
    if sys.argv[1] == "seed9002":
        la, lb = np.random.default_rng(9002).uniform(0, 1, (2, 6, 6))
    else:
        d = json.loads(Path(sys.argv[1]).read_text()); la, lb = np.array(d["la"], float), np.array(d["lb"], float)
    L = int(sys.argv[2]); draws = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    S = Sampler(3)
    R, K = pairings(3, anchor=True), pairings(3)
    total = len(R) * len(K) * len(K)
    g = np.random.default_rng(17)
    experiments = []
    for draw in range(draws):
        A, B = draw_inputs(g, la, lb, L)
        ref = ExactReference(A, B)
        experiments.append((A, B, ref.score(classical_product(A, B)), BestSchedule(ref), BestSchedule(ref)))
    lam_min = np.inf
    for start in range(0, total, 2000):
        idx = np.arange(start, min(start + 2000, total))
        a, rem = np.divmod(idx, len(K) * len(K))
        b, c = np.divmod(rem, len(K))
        rho, kap, gam = R[a], K[b], K[c]
        lam, x = karp(S, la, lb, rho, kap, gam)
        lam_min = min(lam_min, float(lam.min()))
        x = x - x[:, :1]
        rhov = x[:, 1:1 + N]
        sig = -x[:, 1 + N:1 + 2 * N]
        dv = x[:, 1 + 2 * N:1 + 3 * N]
        z = np.zeros((len(idx), N), int)
        Rs = np.concatenate([z, np.rint(L * rhov).astype(int)], axis=1)
        Ss = np.concatenate([z, np.rint(L * sig).astype(int)], axis=1)
        Ts = np.concatenate([np.rint(L * dv).astype(int), z], axis=1)
        zero = np.zeros((len(idx), 6), int)
        for A, B, _, scaled, unscaled in experiments:
            scaled.update(run_routes(A, B, rho, kap, gam, Rs, Ss, Ts), start, lam)
            unscaled.update(run_routes(A, B, rho, kap, gam, zero, zero, zero), start, lam)
    for draw, (_, _, classical, scaled, unscaled) in enumerate(experiments):
        print(f"L = {L}, draw {draw}, {total} fixed representatives: classical {float(classical):.12e}"
              f" | selected shifts {float(scaled.value):.12e} (ties {scaled.count}, first index {scaled.first},"
              f" nominal excess {scaled.excess:.6f}) | unscaled {float(unscaled.value):.12e}"
              f" (ties {unscaled.count}, first index {unscaled.first}) | minimum nominal excess {lam_min:.8f}"
              f" | nominal growth 2^{L * lam_min:.1f}", flush=True)
