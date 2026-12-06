"""Optimize the tropical peak gap of one Strassen level over diagonal gauges.

Entries of A and B are finite base-two log magnitudes (a full nonzero 2x2
pattern). Real-valued gauge exponents describe ideal continuous scaling.
One coordinate of each row, column and inner gauge is fixed to zero.
"""
import argparse
import csv
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from certificate import variant
from scaling import _normal_or_zero
from scalar_core import checked_scalar_core
from schemes import SCHEMES


ROUTES = tuple(product(range(2), repeat=3))
ALL = tuple(product(range(2), repeat=2))
OFF = ((0, 1), (1, 0))


def paths(route=(0, 0, 0)):
    """Enumerate every product column, output and signed-unit path in original coordinates."""
    drow, dinner, dcol = route
    scheme = SCHEMES["S"]
    result = []
    for t in range(scheme.rank):
        nz = [np.flatnonzero(matrix[:, t]) for matrix in (scheme.U, scheme.V, scheme.W)]
        for u, v, w in product(*nz):
            p, k = divmod(int(u), 2)
            l, q = divmod(int(v), 2)
            i, j = divmod(int(w), 2)
            result.append((i ^ drow, j ^ dcol, p ^ drow, k ^ dinner,
                           l ^ dinner, q ^ dcol, t, int(scheme.U[u,t]*scheme.V[v,t]*scheme.W[w,t])))
    return tuple(result)


PATHS = {route: paths(route) for route in ROUTES}


def inequalities(a, b, route=(0, 0, 0), targets=ALL):
    """Return H, y with H*[r1,s1,t1,gap] <= y and the associated path metadata."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != (2, 2) or b.shape != (2, 2) or not np.isfinite([a,b]).all():
        raise ValueError("expected two 2x2 arrays of finite log magnitudes")
    if not targets or any(target not in ALL for target in targets):
        raise ValueError("expected nonempty set of 2x2 output coordinates")
    baseline = (a[:, :, None] + b[None, :, :]).max(axis=1)
    h, y, metadata = [], [], []
    for i,j,p,k,l,q,t,sign in PATHS[route]:
        if (i, j) in targets:
            h.append((p-i, q-j, k-l, -1))
            y.append(baseline[i,j] - a[p,k] - b[l,q])
            metadata.append((i,j,p,k,l,q,t,sign))
    return np.asarray(h), np.asarray(y), metadata


def optimum(a, b, route=(0, 0, 0), targets=ALL):
    h, y, metadata = inequalities(a, b, route, targets)
    result = linprog([0.,0.,0.,1.], A_ub=h, b_ub=y, bounds=(None, None), method="highs")
    if not result.success or np.max(h @ result.x - y) > 1e-8:
        raise ArithmeticError(f"LP infeasible or inaccurate: {result.message}")
    return result.x, -result.ineqlin.marginals, metadata


def solve_all(a, b, targets=ALL):
    return np.array([optimum(a, b, route, targets)[0][-1] for route in ROUTES])


def attain_zero(a, b):
    """Construct one route and three gauge differences realizing zero peak gap."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    x = a[:, 0] - a[:, 1]
    y = b[1, :] - b[0, :]
    if np.max(x) < np.min(y):
        inner, route = np.max(x), (0,0,0)
    elif np.max(y) < np.min(x):
        inner, route = np.max(y), (0,0,0)
    else:
        inner = max(np.min(x), np.min(y))
        route = (int(x[1] < x[0]), 0, int(y[1] > y[0]))
    row = -np.maximum(a[:, 0], a[:, 1] + inner)
    col = -np.maximum(b[0, :], b[1, :] - inner)
    return route, np.array([row[1]-row[0], col[1]-col[0], inner, 0.])


def magnitude_fractions(v):
    return [[Fraction.from_float(abs(float(value))) for value in row] for row in v]


def rounded_log2(ratio):
    """Round log2 of a positive rational using integer comparisons only."""
    e = ratio.numerator.bit_length() - ratio.denominator.bit_length()
    if ratio < Fraction(2)**e:
        e -= 1
    # Equality would require a rational equal to 2**e * sqrt(2).
    return e + int(ratio*ratio > Fraction(2)**(2*e+1))


def _center(x, shifts):
    """Find a common exponent with finite normal scaled inputs if one exists."""
    exponents = np.frexp(x)[1].astype(np.int64) - 1 + shifts
    lo = np.finfo(x.dtype).minexp - int(np.min(exponents))
    hi = np.finfo(x.dtype).maxexp - 1 - int(np.max(exponents))
    if lo > hi:
        raise FloatingPointError("relative gauges cannot keep these operands normal")
    return min(hi, max(lo, -int(np.max(exponents))))


@dataclass
class Gauge:
    a: np.ndarray
    b: np.ndarray
    route: tuple
    row: np.ndarray
    col: np.ndarray
    inner: int

    def restore(self, core):
        if core.shape != (2,2) or core.dtype != self.a.dtype:
            raise ValueError("expected 2x2 core product in input precision")
        _normal_or_zero(core)
        with np.errstate(over="raise", under="raise", invalid="raise"):
            return _normal_or_zero(np.ldexp(core, -self.row[:,None] - self.col[None,:]))


def select_gauge(a, b):
    """Prepare a dense 2x2 Strassen product using exact rational comparisons."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != (2,2) or b.shape != (2,2) or (a == 0).any() or (b == 0).any():
        raise ValueError("this selector requires two 2x2 operands with no zero entry")
    if a.dtype != b.dtype or a.dtype not in (np.float32, np.float64):
        raise TypeError("expected matching binary32 or binary64 operands")
    _normal_or_zero(a)
    _normal_or_zero(b)
    av, bv = magnitude_fractions(a), magnitude_fractions(b)
    x = [r[0]/r[1] for r in av]
    y = [bv[1][j]/bv[0][j] for j in range(2)]
    if max(x) < min(y):
        tau, route = max(x), (0,0,0)
    elif max(y) < min(x):
        tau, route = max(y), (0,0,0)
    else:
        tau = max(min(x), min(y))
        route = (int(x[1] < x[0]), 0, int(y[1] > y[0]))
    row_max = [max(r[0], r[1]*tau) for r in av]
    col_max = [max(bv[0][j], bv[1][j]/tau) for j in range(2)]
    row = np.array([0, rounded_log2(row_max[0]/row_max[1])], dtype=np.int64)
    col = np.array([0, rounded_log2(col_max[0]/col_max[1])], dtype=np.int64)
    inner = rounded_log2(tau)
    ai = row[:,None] + np.array([0,inner])
    bi = col[None,:] - np.array([[0],[inner]])
    ca, cb = _center(a, ai), _center(b, bi)
    with np.errstate(over="raise", under="raise", invalid="raise"):
        left = _normal_or_zero(np.ldexp(a, ai + ca))
        right = _normal_or_zero(np.ldexp(b, bi + cb))
    return Gauge(left, right, route, row+ca, col+cb, inner)


def multiply_gauged(a, b):
    """Seven products in the Strassen core; selection itself has arithmetic cost."""
    plan = select_gauge(a,b)
    with np.errstate(over="raise", under="raise", invalid="raise"):
        return plan.restore(variant(plan.a, plan.b, plan.route, checked_scalar_core))


def exact_peak_ratio(a, b, plan):
    """Exact max routed path / max genuine monomial at its output."""
    av, bv = magnitude_fractions(a), magnitude_fractions(b)
    peak = [[max(av[i][k]*bv[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
    ratios = []
    for i,j,p,k,l,q,_,_ in PATHS[plan.route]:
        shift = int(plan.row[p]-plan.row[i]+plan.col[q]-plan.col[j]+(k-l)*plan.inner)
        ratios.append(av[p][k]*bv[l][q]*Fraction(2)**shift / peak[i][j])
    return max(ratios)


def offdiagonal_formula(a, b, exchange=False):
    """Exact real optimum for the two light outputs of the selected inner route."""
    a, b = np.asarray(a), np.asarray(b)
    k = int(exchange)
    p = np.max(a[0, :] + b[:, 1])
    q = np.max(a[1, :] + b[:, 0])
    g1 = a[0, k] + b[1-k, 1] - p
    g2 = a[1, 1-k] + b[k, 0] - q
    return max(0., (g1 + g2) / 2)


def run(out, random_trials):
    # First exhaust all two-level support masks, then independent integer exponents.
    binary = [np.array(v).reshape(2, 2) for v in product([0, 1], repeat=4)]
    cases = ((f"binary_{i}_{j}", a, b) for i,a in enumerate(binary) for j,b in enumerate(binary))
    rng = np.random.default_rng(87931)
    random = ((f"random_{i}", *rng.integers(-12, 13, size=(2, 2, 2))) for i in range(random_trials))
    rows = []
    for group in (cases, random):
        for name, a, b in group:
            values = solve_all(a, b)
            route, x = attain_zero(a, b)
            h, y, _ = inequalities(a,b,route)
            slack = np.max(h @ x - y)
            if slack != 0 or abs(values.min()) > 1e-8:
                raise ArithmeticError(f"constructive route failed for {name}")
            for exchange in (0, 1):
                off, _, _ = optimum(a, b, (0,exchange,0), OFF)
                if abs(off[-1] - offdiagonal_formula(a,b,exchange)) > 1e-8:
                    raise ArithmeticError(f"off-diagonal formula failed for {name}")
            rows.append(dict(case=name, a=" ".join(map(str,a.flat)), b=" ".join(map(str,b.flat)),
                             min_inner=min(values[0],values[2]), min_eight=values.min(),
                             zero_route="".join(map(str,route)), row=x[0], col=x[1], inner=x[2],
                             constructive_gap=slack,
                             **{"g" + "".join(map(str, key)):v for key,v in zip(ROUTES,values)}))
    out.mkdir(parents=True, exist_ok=True)
    with (out / "gauge_lp_trials.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("results"))
    parser.add_argument("--random-trials", type=int, default=64)
    args = parser.parse_args()
    run(args.out, args.random_trials)

