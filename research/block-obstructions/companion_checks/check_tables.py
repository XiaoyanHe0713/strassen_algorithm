"""Recompute the second paper's tables. Reads the archive's CSV/npz/coefficient tables as data only."""
import csv
import hashlib
import itertools
import math
import sys
from fractions import Fraction as F
from pathlib import Path
from statistics import median

import numpy as np

root = Path(sys.argv[1])
res = root / "results"
frozen = root / "pipeline-data" / "frozen"


def read(name):
    with (res / name).open(encoding="utf-8", newline="") as h:
        return list(csv.DictReader(h))


# ------------------------------------------------------------------ my evaluator (same as round one)
def load(name, dims):
    rows = [list(map(int, line.split())) for line in (root / "data" / name).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    tb = np.array(rows, dtype=np.int64)
    p, q, r = dims
    return dims, tb[:p*q], tb[p*q:p*q+q*r], tb[p*q+q*r:]


def rotate(sch):
    (p, q, r), U, V, W = sch
    R = U.shape[1]
    V2 = np.zeros((r*p, R), dtype=np.int64); W2 = np.zeros((q*p, R), dtype=np.int64)
    for i in range(p):
        for k in range(r):
            V2[k*p+i] = W[i*r+k]
        for j in range(q):
            W2[j*p+i] = U[i*q+j]
    return (q, r, p), V.copy(), V2, W2


B_ = load("madan232-11-48", (2, 3, 2)); C_ = rotate(B_); A_ = rotate(C_)
SCH = {"A": A_, "B": B_, "C": C_, "S": load("strassen", (2, 2, 2))}


def blocks(M, rows, cols):
    h, w = M.shape[0]//rows, M.shape[1]//cols
    return [M[i*h:(i+1)*h, j*w:(j+1)*w] for i in range(rows) for j in range(cols)]


def form(blks, col):
    acc = None
    for r in np.flatnonzero(col):
        if acc is None:
            acc = blks[r].copy() if col[r] > 0 else -blks[r]
        elif col[r] > 0:
            acc = acc + blks[r]
        else:
            acc = acc - blks[r]
    return acc


def fast(a, b, word):
    if not word:
        return a @ b
    (p, q, r), U, V, W = SCH[word[0]]
    Ab, Bb = blocks(a, p, q), blocks(b, q, r)
    out = np.empty((a.shape[0], b.shape[1])); Ob = blocks(out, p, r); seen = [False]*(p*r)
    for tt in range(U.shape[1]):
        P = fast(form(Ab, U[:, tt]), form(Bb, V[:, tt]), word[1:])
        for z in np.flatnonzero(W[:, tt]):
            if not seen[z]:
                Ob[z][...] = P if W[z, tt] > 0 else -P
                seen[z] = True
            elif W[z, tt] > 0:
                Ob[z][...] += P
            else:
                Ob[z][...] -= P
    return out


def pad(M, r, c):
    out = np.zeros((r, c)); out[:M.shape[0], :M.shape[1]] = M
    return out


def strassen1(a, b, bits=(0, 0, 0)):
    m, k = a.shape; n = b.shape[1]
    M, K, N = m + m % 2, k + k % 2, n + n % 2
    A, B = pad(a, M, K), pad(b, K, N)
    if bits[0]:
        A = np.roll(A, M//2, axis=0)
    if bits[1]:
        A = np.roll(A, K//2, axis=1); B = np.roll(B, K//2, axis=0)
    if bits[2]:
        B = np.roll(B, N//2, axis=1)
    Z = fast(A, B, "S")
    if bits[0]:
        Z = np.roll(Z, M//2, axis=0)
    if bits[2]:
        Z = np.roll(Z, N//2, axis=1)
    return Z[:m, :n]


def to_int(M):
    fr = [float(x).as_integer_ratio() for x in M.flat]
    e = max(d.bit_length() - 1 for _, d in fr)
    return np.array([n * ((1 << e) // d) for n, d in fr], dtype=object).reshape(M.shape), e


def reference(a, b):
    ai, ea = to_int(a); bi, eb = to_int(b)
    return ai @ bi, abs(ai) @ abs(bi), ea + eb


def score(z, ref):
    exact, mag, e0 = ref
    zi, ez = to_int(z)
    e = max(e0, ez)
    worst, where, leaks, zeros = F(0), None, 0, 0
    for idx in np.ndindex(z.shape):
        zz = zi[idx] << (e - ez)
        if mag[idx] == 0:
            zeros += 1; leaks += zz != 0
        else:
            v = F(abs(zz - (exact[idx] << (e - e0))), mag[idx] << (e - e0))
            if v > worst:
                worst, where = v, idx
    return float(worst), where, int(leaks), zeros


def e2(x):
    return math.frexp(x)[1] - 1


def dyadic(a, b, word):
    a, b = a.copy(), b.copy()
    R = np.zeros(a.shape[0], dtype=int); S = np.zeros(b.shape[1], dtype=int)
    for step in word:
        if step == "O":
            er = np.array([e2(v) if v > 0 else 0 for v in np.abs(a).max(axis=1)])
            es = np.array([e2(v) if v > 0 else 0 for v in np.abs(b).max(axis=0)])
            a = np.ldexp(a, -er[:, None]); b = np.ldexp(b, -es[None, :]); R += er; S += es
        else:
            d = np.array([round((e2(y) - e2(x)) / 2) if x > 0 and y > 0 else 0
                          for x, y in zip(np.abs(a).max(axis=0), np.abs(b).max(axis=1))])
            a = np.ldexp(a, d[None, :]); b = np.ldexp(b, -d[:, None])
    return a, b, lambda z: np.ldexp(z, R[:, None] + S[None, :])


def continuous(a, b, word):
    a, b = a.copy(), b.copy()
    R = np.ones(a.shape[0]); S = np.ones(b.shape[1])
    for step in word:
        if step == "O":
            r = np.abs(a).max(axis=1); s = np.abs(b).max(axis=0)
            r[r == 0] = 1; s[s == 0] = 1
            a = a / r[:, None]; b = b / s[None, :]; R = R * r; S = S * s
        else:
            ca = np.abs(a).max(axis=0); rb = np.abs(b).max(axis=1)
            ok = (ca > 0) & (rb > 0)
            d = np.ones_like(ca); d[ok] = np.sqrt(rb[ok] / ca[ok])
            a = a * d[None, :]; b = b / d[:, None]
    return a, b, lambda z: R[:, None] * z * S[None, :]


def peak_gap(a, b, bits):
    """Max-plus evaluation of one Strassen level with classical leaves; worst T - log2 M on positive denominators."""
    m, k = a.shape; n = b.shape[1]
    M, K, N = m + m % 2, k + k % 2, n + n % 2
    with np.errstate(divide="ignore"):
        LA, LB = np.log2(np.abs(pad(a, M, K))), np.log2(np.abs(pad(b, K, N)))

    def mp(L, Rr):
        return (L[:, :, None] + Rr[None, :, :]).max(axis=1)
    classical = mp(LA, LB)
    if bits[0]:
        LA = np.roll(LA, M//2, axis=0)
    if bits[1]:
        LA = np.roll(LA, K//2, axis=1); LB = np.roll(LB, K//2, axis=0)
    if bits[2]:
        LB = np.roll(LB, N//2, axis=1)
    (_, U, V, W) = SCH["S"]
    Ab, Bb = blocks(LA, 2, 2), blocks(LB, 2, 2)
    T = np.full((M, N), -np.inf); Tb = blocks(T, 2, 2)
    for t in range(7):
        left = np.maximum.reduce([Ab[r] for r in np.flatnonzero(U[:, t])])
        right = np.maximum.reduce([Bb[r] for r in np.flatnonzero(V[:, t])])
        P = mp(left, right)
        for z in np.flatnonzero(W[:, t]):
            np.maximum(Tb[z], P, out=Tb[z])
    if bits[0]:
        T = np.roll(T, M//2, axis=0)
    if bits[2]:
        T = np.roll(T, N//2, axis=1)
    T, classical = T[:m, :n], classical[:m, :n]
    live = np.isfinite(classical)
    fill = int(np.sum(~live & np.isfinite(T)))
    return float((T[live] - classical[live]).max()), fill


# ------------------------------------------------------------------ Table 1
print("== Table 1 (wide case): my own evaluator and my own scaling code, nine seeds ==")
ROT = ["".join(w) for w in itertools.permutations("ABC")]
row = (np.arange(24) >= 12).astype(int); col = (np.arange(96) >= 48).astype(int)
mine = {}
for seed in range(8101, 8110):
    g = np.random.default_rng(seed)
    a = np.ldexp(g.uniform(-1, 1, (24, 24)), 12*row[:, None])
    b = np.ldexp(g.uniform(-1, 1, (24, 96)), 12*col[None, :])
    ref = reference(a, b)
    preps = {"none": (a, b, lambda z: z), "dyadic_O": dyadic(a, b, "O"), "ballard_O": continuous(a, b, "O"),
             "ballard_I": continuous(a, b, "I"), "ballard_OI4": continuous(a, b, "OI"*4),
             "ballard_IO4": continuous(a, b, "IO"*4)}
    for name, (x, y, back) in preps.items():
        for w in ROT + [""]:
            mine.setdefault((name, w or "GEMM"), []).append(score(back(fast(x, y, w)), ref)[0])
arch = {(r["scaling"], r["word"]): float(r["median_eta"]) for r in read("controls_wide_summary.csv")}
for name in ("none", "dyadic_O", "ballard_I", "ballard_O", "ballard_OI4", "ballard_IO4"):
    print(f"  {name:12s} " + "  ".join(f"{w}: mine {median(mine[name, w]):.3g} / archived {arch[name, w]:.3g}"
                                       for w in ("ABC", "BAC", "GEMM")))
six = [median(mine["ballard_O", w]) for w in ROT]
print(f"  continuous O, six order medians span [{min(six):.3g}, {max(six):.3g}] (paper: 1.04e-15 to 1.41e-15);"
      f" unscaled ABC/BAC = {median(mine['none', 'ABC'])/median(mine['none', 'BAC']):.0f}")

# ------------------------------------------------------------------ Ballard example CSV, sweep CSV, LP CSV
print("\n== archived control CSVs ==")
ex = read("controls_ballard_examples.csv")
for q in ("52", "53", "54", "60"):
    rows = [r for r in ex if r["example"] == "17" and r["q"] == q and r["word"] == "S"]
    rel = sorted({r["target_relative_error"] for r in rows}); fro = sorted({f"{float(r['relative_fro']):.3g}" for r in rows})
    gem = sorted({r["target_relative_error"] for r in ex if r["example"] == "17" and r["q"] == q and r["word"] == "GEMM"})
    print(f"  Example 17, q={q}: {len(rows)} Strassen rows, relative error at target {rel}, relative Frobenius {fro}; GEMM {gem}")
qs = sorted({int(r["q"]) for r in ex if r["example"] == "17"})
print("  q values:", qs[0], "to", qs[-1], "count", len(qs), "| preparations:", len({r["scaling"] for r in ex}))
sw = read("gauge_sweep.csv")
bad = [r for r in sw if r["inner_swap"] == "0" and int(r["q"]) >= int(r["p"]) + 1
       and float(r["c12_over_z"]) != 0 and float(r["c21_over_z"]) != 0]
swapbad = [r for r in sw if r["inner_swap"] == "1" and int(r["q"]) >= int(r["p"]) + 1
           and not (float(r["c12_over_z"]) == 2 and float(r["c21_over_z"]) == 2)]
print(f"  gauge_sweep.csv: {len(sw)} rows; fixed route with q>=p+1 and both off-diagonals nonzero: {len(bad)};"
      f" swapped route not returning 2z: {len(swapbad)}; d range {min(int(r['d']) for r in sw)}..{max(int(r['d']) for r in sw)}")
lp = read("gauge_lp_trials.csv")
print(f"  gauge_lp_trials.csv: {len(lp)} rows; binary-mask rows {sum(r['case'].startswith('binary') for r in lp)};"
      f" positive optimum for both inner routes: {sum(float(r['min_inner']) > 1e-9 for r in lp)};"
      f" worst constructive gap {max(abs(float(r['constructive_gap'])) for r in lp)};"
      f" worst optimum over all eight routes {max(float(r['min_eight']) for r in lp)}")

# ------------------------------------------------------------------ Table 2 from the CSV and against my own run
print("\n== Table 2 from scalar_trials.csv ==")
st = read("scalar_trials.csv")
for method in ("GEMM", "raw-S", "dyadic-OI4", "continuous-OI4", "dyadic-OI4-search", "continuous-OI4-search",
               "continuous-IO-sort", "continuous-OIO-sort", "constructive", "exponent-only"):
    line = []
    for w in ("0", "8", "24", "60"):
        v = [float(r["eta_max"]) for r in st if r["method"] == method and r["width"] == w]
        line.append(f"{max(v):.3g} (n={len(v)})")
    print(f"  {method:24s}" + "  ".join(line))
v = [float(r["eta_max"]) for r in st if r["method"] == "continuous-OI4" and r["width"] == "60"]
print(f"  w=60 continuous fixed route: median {median(v):.3g}; fraction of pairs with eta > 1e-12: {sum(x > 1e-12 for x in v)}/128;"
      f" > 1e-3: {sum(x > 1e-3 for x in v)}/128")
for method in ("constructive", "exponent-only"):
    pr = [float(r["exact_peak_ratio"]) for r in st if r["method"] == method]
    print(f"  {method}: largest archived peak ratio {max(pr):.4f} over {len(pr)} trials")

# ------------------------------------------------------------------ pipeline: manifest, Table 3, the quoted cases
print("\n== frozen LU panels ==")
panels = read("pipeline_panels.csv")
sha_ok = 0
data = {}
for prow in panels:
    with np.load(frozen / f"{prow['panel_id']}.npz", allow_pickle=False) as z:
        left, right, trailing, perm = (np.array(z[k]) for k in ("left", "right", "trailing", "permutation"))
    data[prow["panel_id"]] = (left, right, trailing, perm)
    digest = lambda M: hashlib.sha256(np.ascontiguousarray(M, dtype="<f8").tobytes()).hexdigest()
    sha_ok += (digest(left) == prow["left_sha256"]) + (digest(right) == prow["right_sha256"]) + (digest(trailing) == prow["trailing_sha256"])
print(f"  operand checksums matching the manifest: {sha_ok} of {3*len(panels)}")

table3 = {}
tot = {}
keep = {}
for prow in panels:
    left, right, _, _ = data[prow["panel_id"]]
    ref = reference(left, right)
    xd, yd, backd = dyadic(left, right, "OI"*4)
    xc, yc, backc = continuous(left, right, "OI"*4)
    runs = {"GEMM": left @ right, "raw S": strassen1(left, right), "dyadic S": backd(strassen1(xd, yd)),
            "continuous S": backc(strassen1(xc, yc))}
    for name, z in runs.items():
        eta, where, leaks, zeros = score(z, ref)
        key = (prow["matrix"], name)
        table3[key] = max(table3.get(key, 0.0), eta)
        t = tot.setdefault(key, [0, 0, 0]); t[0] += leaks; t[1] += zeros; t[2] += z.size
        keep[prow["panel_id"], name] = (eta, where, z, ref)
print("  Table 3 recomputed (max eta+ over five panels):")
for m in ("bcsstk02", "west0067", "neutral", "graded"):
    print(f"    {m:9s}" + "  ".join(f"{n}: {table3[m, n]:.3g}" for n in ("GEMM", "raw S", "dyadic S", "continuous S")))
print("  west0067 entries / zero denominators:", tot["west0067", "GEMM"][2], "/", tot["west0067", "GEMM"][1],
      "| leaks GEMM, raw, dyadic, continuous:", [tot["west0067", n][0] for n in ("GEMM", "raw S", "dyadic S", "continuous S")])
left, right, _, _ = data["bcsstk02-000"]
span = lambda v: float(np.log2(v[v > 0].max() / v[v > 0].min()))
print(f"  bcsstk02-000 row-max span of X {span(np.abs(left).max(axis=1)):.2f} bits, column-max span of Y {span(np.abs(right).max(axis=0)):.2f} bits")
eta, where, z, ref = keep["west0067-024", "dyadic S"]
exact = F(int(ref[0][3, 20]), 1 << ref[2])
h = [left_ * right_ for left_, right_ in zip(data["west0067-024"][0][3], data["west0067-024"][1][:, 20]) if left_ * right_ != 0]
print(f"  west0067-024 dyadic fixed: eta+ {eta:.4g} at {where}; exact value at (3,20) {float(exact):.6g}, computed {z[3, 20]:.6g},"
      f" nonzero terms there {len(h)} signs {sorted({int(np.sign(t)) for t in h})}; continuous panel max {keep['west0067-024', 'continuous S'][0]:.3g}")

print("  west0067-036, dyadic (OI)^4 then the eight half-swap routes (mine | archived):")
left, right, trailing, _ = data["west0067-036"]
ref = reference(left, right)
xd, yd, backd = dyadic(left, right, "OI"*4)
arch = {r["variant"]: r for r in read("pipeline_variants.csv") if r["panel_id"] == "west0067-036"}
for bits in itertools.product((0, 1), repeat=3):
    z = backd(strassen1(xd, yd, bits))
    eta, where, leaks, zeros = score(z, ref)
    gap, fill = peak_gap(xd, yd, bits)
    tag = "".join(map(str, bits)); r = arch[tag]
    extra = ""
    if tag == "001":
        extra = f" | at (1,15): exact {float(F(int(ref[0][1, 15]), 1 << ref[2])):.3g}, computed {z[1, 15]:.3g}, C22 there {trailing[1, 15]}"
    print(f"    {tag}: eta+ {eta:.3g} | {float(r['eta_positive_max']):.3g}   leaks {leaks} | {r['leaked_zeros']}   "
          f"peak gap {gap:.2f} | {float(r['peak_gap']):.2f}   predicted fill {fill} | {r['predicted_fill']}{extra}")

# ------------------------------------------------------------------ are the controls what the paper says they are?
print("\n== regenerate the neutral control from its stated seed and factor it myself ==")


def blocked_lu(A, width=12):
    A = A.copy(); n = len(A); perm = np.arange(n); snaps = []
    for start in range(0, n, width):
        stop = min(start + width, n)
        for j in range(start, stop):
            p = j + int(np.argmax(np.abs(A[j:, j])))
            if p != j:
                A[[j, p]] = A[[p, j]]; perm[[j, p]] = perm[[p, j]]
            A[j+1:, j] /= A[j, j]
            A[j+1:, j+1:stop] -= np.outer(A[j+1:, j], A[j, j+1:stop])
        if stop < n:
            for j in range(start, stop):                       # forward substitution with unit L11
                A[j+1:stop, stop:] -= np.outer(A[j+1:stop, j], A[j, stop:])
            snaps.append((A[stop:, start:stop].copy(), A[start:stop, stop:].copy(), A[stop:, stop:].copy(), perm.copy()))
            A[stop:, stop:] -= A[stop:, start:stop] @ A[start:stop, stop:]
    return snaps


base = np.random.default_rng(20261204).uniform(-1, 1, (66, 66))
worst = 0.0; perm_same = True
for (L, U, T, perm), start in zip(blocked_lu(base), (0, 12, 24, 36, 48)):
    fl, fr, ft, fp = data[f"neutral-{start:03d}"]
    for mineM, theirs in ((L, fl), (U, fr), (T, ft)):
        worst = max(worst, float(np.max(np.abs(mineM - theirs) / np.maximum(np.abs(theirs), 1e-300))))
    perm_same &= bool(np.array_equal(perm, fp))
print(f"  five neutral panels: permutations identical {perm_same}; largest relative difference in any L21/U12/C22 entry {worst:.3g}")
shifts_seen = []
same_left = True
for start in (0, 12, 24, 36, 48):
    nl, nr, _, _ = data[f"neutral-{start:03d}"]; gl, gr, _, _ = data[f"graded-{start:03d}"]
    same_left &= bool(np.array_equal(nl, gl))
    ratio = gr / nr
    assert np.all(ratio == ratio[0:1, :])
    shifts_seen.append(np.log2(ratio[0]))
print(f"  graded control: L21 bit-identical to neutral {same_left}; column factors are exact powers of two,"
      f" exponents on the first panel run {shifts_seen[0][0]:.0f} .. {shifts_seen[0][-1]:.0f}")
