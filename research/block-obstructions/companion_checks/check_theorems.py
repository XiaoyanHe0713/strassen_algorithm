"""Independent checks of the second paper's theorems. Imports nothing from the archive.

Strassen's seven products are hard-coded from the formulas printed in the paper.
"""
import itertools
import math
import random
from fractions import Fraction as F

import numpy as np

# A = [[a,b],[c,d]], B = [[e,f],[g,h]], indices 0-based (row, col)
LEFT = [[((0, 0), 1), ((1, 1), 1)], [((1, 0), 1), ((1, 1), 1)], [((0, 0), 1)], [((1, 1), 1)],
        [((0, 0), 1), ((0, 1), 1)], [((0, 0), -1), ((1, 0), 1)], [((0, 1), 1), ((1, 1), -1)]]
RIGHT = [[((0, 0), 1), ((1, 1), 1)], [((0, 0), 1)], [((0, 1), 1), ((1, 1), -1)], [((0, 0), -1), ((1, 0), 1)],
         [((1, 1), 1)], [((0, 0), 1), ((0, 1), 1)], [((1, 0), 1), ((1, 1), 1)]]
OUT = {(0, 0): [(0, 1), (3, 1), (4, -1), (6, 1)], (0, 1): [(2, 1), (4, 1)],
       (1, 0): [(1, 1), (3, 1)], (1, 1): [(0, 1), (1, -1), (2, 1), (5, 1)]}
ROUTES = list(itertools.product((0, 1), repeat=3))


def strassen(A, B):
    """Generic over the number type; same accumulation order as the paper states."""
    prods = []
    for lt, rt in zip(LEFT, RIGHT):
        def form(M, terms):
            (i, k), s = terms[0]
            v = M[i][k] if s > 0 else -M[i][k]
            for (i, k), s in terms[1:]:
                v = v + M[i][k] if s > 0 else v - M[i][k]
            return v
        prods.append(form(A, lt) * form(B, rt))
    C = [[None, None], [None, None]]
    for (i, j), terms in OUT.items():
        t, s = terms[0]
        v = prods[t] if s > 0 else -prods[t]
        for t, s in terms[1:]:
            v = v + prods[t] if s > 0 else v - prods[t]
        C[i][j] = v
    return C


rng = random.Random(11)
ok = True
for _ in range(200):
    A = [[rng.randint(-9, 9) for _ in range(2)] for _ in range(2)]
    B = [[rng.randint(-9, 9) for _ in range(2)] for _ in range(2)]
    ref = [[sum(A[i][k]*B[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
    ok &= strassen(A, B) == ref
print("hard-coded Strassen is an exact identity on integers:", ok)


def paths(route=(0, 0, 0)):
    """(i,j,p,k,l,q,sign) in ORIGINAL coordinates for the permuted schedule."""
    dr, dk, dc = route
    res = []
    for (i, j), terms in OUT.items():
        for t, sw in terms:
            for ((p, k), su) in LEFT[t]:
                for ((l, q), sv) in RIGHT[t]:
                    res.append((i ^ dr, j ^ dc, p ^ dr, k ^ dk, l ^ dk, q ^ dc, su*sv*sw))
    return res


P0 = paths()
per_out = {o: sum(1 for x in P0 if (x[0], x[1]) == o) for o in OUT}
hist = [0, 0, 0, 0]
for i, j, p, k, l, q, s in P0:
    hist[(p != i) + (q != j) + (k != l)] += 1
depth = {o: len(OUT[o]) - 1 + max(len(LEFT[t]) + len(RIGHT[t]) - 2 for t, _ in OUT[o]) + 1 for o in OUT}
print("signed paths:", len(P0), "per output:", per_out, "| by number of nonzero gauge coefficients:", hist,
      "| rounding depth per output:", depth)

# ---------------- Theorem 2: obstruction under every dyadic scaling ----------------
print("\n== Theorem 2 ==")
for dtype, p in ((np.float64, 53), (np.float32, 24)):
    viol = swap_bad = cases = 0
    g = np.random.default_rng(5)
    for q in range(p - 3, p + 12):
        z = dtype(2.0) ** dtype(-q)
        base = [[dtype(1), z], [z, dtype(1)]]
        for d in range(-15, 16):
            for _ in range(4):
                r = g.integers(-8, 9, 2); c = g.integers(-8, 9, 2); t = np.array([d, 0])
                A = [[np.ldexp(base[i][k], int(r[i] + t[k])) for k in range(2)] for i in range(2)]
                B = [[np.ldexp(base[h][j], int(c[j] - t[h])) for j in range(2)] for h in range(2)]
                C = strassen(A, B)
                c12 = np.ldexp(C[0][1], int(-r[0] - c[1])); c21 = np.ldexp(C[1][0], int(-r[1] - c[0]))
                assert type(C[0][1]) is dtype
                cases += 1
                if q >= p + 1 and not (c12 == 0 or c21 == 0):
                    viol += 1
        if q >= p + 1:
            S = [[z, dtype(1)], [dtype(1), z]]          # inner swap, identity scaling
            C = strassen(S, S)
            if not (C[0][1] == 2*z and C[1][0] == 2*z):
                swap_bad += 1
    print(f"  {np.dtype(dtype).name}: {cases} scaled runs; q>=p+1 with BOTH off-diagonals nonzero: {viol}; "
          f"inner-swap failures to return 2z: {swap_bad}")
for q in (52, 53, 54, 60):
    z = 2.0**-q
    C = strassen([[1.0, z], [z, 1.0]], [[1.0, z], [z, 1.0]])
    print(f"  identity scaling, q={q}: computed c12/z = {C[0][1]/z}, relative error {abs(C[0][1]-2*z)/(2*z)}")

# ---------------- Theorem 3 / Corollary 4: construction in exact arithmetic ----------------
print("\n== Theorem 3 and Corollary 4 (exact rational magnitudes) ==")


def construct(Am, Bm):
    """Paper's interval-endpoint rule. Am, Bm are positive Fractions. Returns route, rho, sigma, tau."""
    X = [Am[i][0] / Am[i][1] for i in range(2)]
    Y = [Bm[1][j] / Bm[0][j] for j in range(2)]
    if max(X) < min(Y):
        tau, route = max(X), (0, 0, 0)
    elif max(Y) < min(X):
        tau, route = max(Y), (0, 0, 0)
    else:
        tau = max(min(X), min(Y))
        route = (int(X[1] < X[0]), 0, int(Y[1] > Y[0]))
    rho = [1 / max(Am[i][0], Am[i][1] * tau) for i in range(2)]
    sig = [1 / max(Bm[0][j], Bm[1][j] / tau) for j in range(2)]
    return route, rho, sig, tau


def worst_ratio(Am, Bm, route, rho, sig, tau):
    T = [F(1), tau]
    M = [[max(Am[i][k] * Bm[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
    return max(Am[p][k] * Bm[l][q] * rho[p] * sig[q] * T[k] / (rho[i] * sig[j] * T[l]) / M[i][j]
               for i, j, p, k, l, q, _ in paths(route))


def round_log2(v):
    e = v.numerator.bit_length() - v.denominator.bit_length()
    if v < F(2) ** e:
        e -= 1
    return e + int(v * v > F(2) ** (2 * e + 1))


def floor_log2(v):
    e = v.numerator.bit_length() - v.denominator.bit_length()
    return e - 1 if v < F(2) ** e else e


def dyadic_gauge(Am, Bm):
    route, rho, sig, tau = construct(Am, Bm)
    er, es, et = round_log2(rho[1] / rho[0]), round_log2(sig[1] / sig[0]), round_log2(tau)
    return route, [0, er], [0, es], et


def exponent_gauge(Am, Bm):
    Ap = [[F(2) ** floor_log2(x) for x in row] for row in Am]
    Bp = [[F(2) ** floor_log2(x) for x in row] for row in Bm]
    route, rho, sig, tau = construct(Ap, Bp)
    return route, [0, round_log2(rho[1] / rho[0])], [0, round_log2(sig[1] / sig[0])], round_log2(tau)


def rnd_mag(rng, width, style):
    if style == 0:
        m = F(rng.randint(2**20, 2**21 - 1), 2**20)
    elif style == 1:
        m = F(1) + F(rng.randint(0, 3), 2**30)                    # just above a binade boundary
    elif style == 2:
        m = F(2) - F(rng.randint(1, 4), 2**30)                    # just below the next one
    else:
        m = F(round(math.sqrt(2) * 2**30) + rng.randint(-3, 3), 2**30)   # near sqrt(2)
    return m * F(2) ** rng.randint(-width, width)


rng = random.Random(2026)
worst_ideal = worst_dy = worst_ex = F(0)
n = 0
for width in (0, 1, 3, 12, 60):
    for _ in range(6000):
        style = rng.randint(0, 3)
        Am = [[rnd_mag(rng, width, rng.choice((style, 0))) for _ in range(2)] for _ in range(2)]
        Bm = [[rnd_mag(rng, width, rng.choice((style, 0))) for _ in range(2)] for _ in range(2)]
        route, rho, sig, tau = construct(Am, Bm)
        worst_ideal = max(worst_ideal, worst_ratio(Am, Bm, route, rho, sig, tau))
        route, er, es, et = dyadic_gauge(Am, Bm)
        worst_dy = max(worst_dy, worst_ratio(Am, Bm, route, [F(2)**e for e in er], [F(2)**e for e in es], F(2)**et))
        route, er, es, et = exponent_gauge(Am, Bm)
        worst_ex = max(worst_ex, worst_ratio(Am, Bm, route, [F(2)**e for e in er], [F(2)**e for e in es], F(2)**et))
        n += 1
print(f"  {n} random and boundary-hugging pairs: worst routed/genuine ratio  ideal real gauge = {float(worst_ideal)}"
      f"  | rounded dyadic = {float(worst_dy):.6f} (claim <= 2)  | exponent-only = {float(worst_ex):.6f} (claim < 4)")

# sharpness examples from the paper
v = F(14142, 10000)                                   # just below sqrt(2)
Am = [[F(1), F(1)], [v, v]]; Bm = [[F(1), v], [F(1), v]]
route, er, es, et = dyadic_gauge(Am, Bm)
print("  sharpness example for factor 2: route", route, "gauge", er, es, et, "ratio",
      float(worst_ratio(Am, Bm, route, [F(2)**e for e in er], [F(2)**e for e in es], F(2)**et)), "v^2 =", float(v*v))
best = None
for target in ("00", "11"):
    w = F(19999, 10000)
    Am = [[F(1), F(1)], [F(1), F(1)]]; Bm = [[F(1), F(1)], [F(1), F(1)]]
    if target == "00":
        Am[1][1] = w; Bm[1][1] = w
    else:
        Am[0][0] = w; Bm[0][0] = w
    route, er, es, et = exponent_gauge(Am, Bm)
    r = worst_ratio(Am, Bm, route, [F(2)**e for e in er], [F(2)**e for e in es], F(2)**et)
    best = r if best is None else max(best, r)
print("  exponent-only selector on the all-in-[1,2) adversary: worst ratio", float(best), "(tends to 4)")

# is the row/column sort really needed, i.e. do the two 'inner' routes alone fail?
la = [[0, 0], [0, 1]]; lb = [[0, 1], [0, 0]]
m = [[max(la[i][k] + lb[k][j] for k in range(2)) for j in range(2)] for i in range(2)]


def gap_at(route, r1, s1, t1):
    r, s, t = [0, r1], [0, s1], [0, t1]
    return max(la[p][k] + lb[l][q] - m[i][j] + r[p] - r[i] + s[q] - s[j] + t[k] - t[l]
               for i, j, p, k, l, q, _ in paths(route))


grid = [F(x, 8) for x in range(-24, 25)]
for route in ((0, 0, 0), (0, 1, 0)):
    best = min(gap_at(route, r1, s1, t1) for r1 in grid for s1 in grid for t1 in grid)
    print(f"  counterexample logs a=(0,0;0,1), b=(0,1;0,0): route {route} best gap on a 1/8 grid = {best}")
print("   constructed route (1,0,0) with gauge (0,0,-1):", gap_at((1, 0, 0), 0, 0, -1))

# ---------------- floating-point forward error of the full selectors ----------------
print("\n== measured forward error of the adaptive seven-product algorithm (binary64, exact reference) ==")
u = F(1, 2**53); g6 = 6*u / (1 - 6*u)


def run_selector(a, b, gauge):
    Am = [[abs(F(float(x))) for x in row] for row in a]; Bm = [[abs(F(float(x))) for x in row] for row in b]
    (dr, dk, dc), er, es, et = gauge(Am, Bm)
    T = [0, et]
    As = [[math.ldexp(a[i][k], er[i] + T[k]) for k in range(2)] for i in range(2)]
    Bs = [[math.ldexp(b[l][q], es[q] - T[l]) for q in range(2)] for l in range(2)]
    Ap = [[As[i ^ dr][k ^ dk] for k in range(2)] for i in range(2)]
    Bp = [[Bs[l ^ dk][q ^ dc] for q in range(2)] for l in range(2)]
    Cp = strassen(Ap, Bp)
    return [[math.ldexp(Cp[i ^ dr][j ^ dc], -er[i] - es[j]) for j in range(2)] for i in range(2)]


def err_over_peak(a, b, c):
    worst = F(0)
    for i in range(2):
        for j in range(2):
            terms = [F(a[i][k]) * F(b[k][j]) for k in range(2)]
            worst = max(worst, abs(F(c[i][j]) - sum(terms)) / max(abs(x) for x in terms))
    return worst


rng = random.Random(77)
w_con = w_exp = w_raw = F(0)
for width in (0, 4, 24, 60, 200):
    for _ in range(4000):
        a = [[math.ldexp(rng.choice((-1, 1)) * rng.uniform(0.5, 1), rng.randint(-width, width)) for _ in range(2)] for _ in range(2)]
        b = [[math.ldexp(rng.choice((-1, 1)) * rng.uniform(0.5, 1), rng.randint(-width, width)) for _ in range(2)] for _ in range(2)]
        w_con = max(w_con, err_over_peak(a, b, run_selector(a, b, dyadic_gauge)))
        w_exp = max(w_exp, err_over_peak(a, b, run_selector(a, b, exponent_gauge)))
        if width <= 60:
            w_raw = max(w_raw, err_over_peak(a, b, strassen(a, b)))
print(f"  20000 signed pairs, exponents up to +-200: worst |error|/max genuine term, in units of u:"
      f" exact-ratio selector {float(w_con/u):.2f} (bound 24*gamma6 = {float(24*g6/u):.0f}u);"
      f" exponent-only {float(w_exp/u):.2f} (bound {float(48*g6/u):.0f}u); raw Strassen {float(w_raw/u):.3g}")

# ---------------- Table 2 rows I can regenerate from the described seeds ----------------
print("\n== Table 2 regenerated (worst eta over 128 pairs per width) ==")


def eta_max(a, b, c):
    worst = F(0)
    for i in range(2):
        for j in range(2):
            terms = [F(float(a[i][k])) * F(float(b[k][j])) for k in range(2)]
            worst = max(worst, abs(F(float(c[i][j])) - sum(terms)) / sum(abs(x) for x in terms))
    return float(worst)


for width in (0, 8, 24, 60):
    rows = {"GEMM": 0.0, "raw": 0.0, "constructed": 0.0, "exponent-only": 0.0}
    for i in range(128):
        g = np.random.default_rng(473000 + i)
        signs = g.choice([-1., 1.], size=(2, 2, 2)); fr = g.uniform(.5, 1., size=(2, 2, 2))
        a, b = np.ldexp(signs * fr, g.integers(-width, width + 1, size=(2, 2, 2)))
        al, bl = a.tolist(), b.tolist()
        rows["GEMM"] = max(rows["GEMM"], eta_max(al, bl, (a @ b).tolist()))
        rows["raw"] = max(rows["raw"], eta_max(al, bl, strassen(al, bl)))
        rows["constructed"] = max(rows["constructed"], eta_max(al, bl, run_selector(al, bl, dyadic_gauge)))
        rows["exponent-only"] = max(rows["exponent-only"], eta_max(al, bl, run_selector(al, bl, exponent_gauge)))
    print(f"  w={width:2d}: " + "  ".join(f"{k} {v:.3g}" for k, v in rows.items()))

# ---------------- Proposition 5: two standard steps plus a sort ----------------
print("\n== Proposition 5 (exact log-domain arithmetic) ==")


def step_O(a, b):
    r = [max(a[i]) for i in range(2)]; s = [max(b[0][j], b[1][j]) for j in range(2)]
    return [[a[i][k] - r[i] for k in range(2)] for i in range(2)], [[b[k][j] - s[j] for j in range(2)] for k in range(2)]


def step_I(a, b):
    d = [(max(b[k]) - max(a[0][k], a[1][k])) / 2 for k in range(2)]
    return [[a[i][k] + d[k] for k in range(2)] for i in range(2)], [[b[k][j] - d[k] for j in range(2)] for k in range(2)]


def fixed_gap(a, b, route):
    mm = [[max(a[i][k] + b[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
    return max(a[p][k] + b[l][q] - mm[i][j] for i, j, p, k, l, q, _ in paths(route))


def sort_route(a, b):
    x = [a[i][0] - a[i][1] for i in range(2)]; y = [b[1][j] - b[0][j] for j in range(2)]
    return (int(x[1] < x[0]), 0, int(y[1] > y[0]))


rng = random.Random(404)
bad_io = bad_oio = 0; worst_fixed = F(0); trials = 0
for W in (1, 2, 5, 40):
    for _ in range(10000):
        a = [[F(rng.randint(-2*W, 2*W), 2) for _ in range(2)] for _ in range(2)]
        b = [[F(rng.randint(-2*W, 2*W), 2) for _ in range(2)] for _ in range(2)]
        route = sort_route(a, b)
        a1, b1 = step_O(*step_I(a, b))
        bad_io += fixed_gap(a1, b1, route) != 0
        a2, b2 = step_O(*step_I(*step_O(a, b)))
        bad_oio += fixed_gap(a2, b2, route) != 0
        worst_fixed = max(worst_fixed, fixed_gap(a1, b1, (0, 0, 0)))
        trials += 1
print(f"  {trials} random log-magnitude pairs: nonzero gap after I,O + sort: {bad_io}; after O,I,O + sort: {bad_oio};"
      f" worst gap of the FIXED route after I,O: {float(worst_fixed)} bits")
a = [[F(1), F(0)], [F(1), F(0)]]; b = [[F(1), F(0)], [F(1), F(1)]]
print("  one-step counterexample, gaps for the 8 routes:")
print("    unscaled:", [str(fixed_gap(a, b, r)) for r in ROUTES])
print("    after O :", [str(fixed_gap(*step_O(a, b), r)) for r in ROUTES])
print("    after I :", [str(fixed_gap(*step_I(a, b), r)) for r in ROUTES])
