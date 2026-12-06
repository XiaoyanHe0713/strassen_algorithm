"""Longer adversarial search for a 6x6 input (3x3 blocks, balanced split, no padding) on which EVERY
relabelling has positive excess, and for how large that excess can be made.

Exact objective  f(A, B) = min over all 864,000 relabellings of the excess (maximum cycle mean, Karp).
Inputs are log-magnitudes in [0, 1], so f is directly "excess as a fraction of the magnitude spread".

Search: counterexample-guided local search.  A chain keeps an ACTIVE SET of relabellings (those with the
smallest excess seen so far).  Moves are judged on the active set only (cheap upper bound on f); every so
often all 864,000 relabellings are enumerated, which gives the exact f and adds the relabellings that the
active set missed.  A state is only ever reported with its exact f.

Usage: search6.py profile | search6.py run MINUTES OUT.json [start.json]
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from embed6 import pairings
from probe import Sampler

S = None
R = K = None
NR = NK = 0
M_SOFT = 12            # objective during the search: mean of the M_SOFT smallest excesses
ACTIVE = 6000
CHUNK = 4000


def init():
    global S, R, K, NR, NK
    S = Sampler(3)
    R, K = pairings(3, anchor=True), pairings(3)
    NR, NK = len(R), len(K)


def decode(idx):
    a, rem = np.divmod(idx, NK * NK)
    b, c = np.divmod(rem, NK)
    return R[a], K[b], K[c]


def full(la, lb):
    """Excess of every relabelling, float32 array of length 864,000."""
    out = np.empty(NR * NK * NK, np.float32)
    for s in range(0, len(out), CHUNK):
        idx = np.arange(s, min(s + CHUNK, len(out)))
        out[idx] = S.gaps(la, lb, *decode(idx))
    return out


def subset(la, lb, idx):
    out = np.empty(len(idx))
    for s in range(0, len(idx), CHUNK):
        out[s:s + CHUNK] = S.gaps(la, lb, *decode(idx[s:s + CHUNK]))
    return out


def soft(g):
    """Mean of the smallest few excesses, mixed with the mean of the smallest 150 so that inputs with
    dozens of zero-excess relabellings still give a slope to climb."""
    k = min(M_SOFT, len(g)); k2 = min(150, len(g))
    part = np.partition(g, k2 - 1)[:k2]
    return float(0.5 * np.sort(part)[:k].mean() + 0.5 * part.mean())


def chain(task):
    seed, minutes, start = task
    g = np.random.default_rng(seed)
    if start is None:
        la, lb = g.uniform(0, 1, (2, 6, 6))
    elif start == "s9002":                                      # the random input already known to have no zero-excess relabelling
        la, lb = np.random.default_rng(9002).uniform(0, 1, (2, 6, 6))
    else:
        la, lb = np.array(start[0], float), np.array(start[1], float)
    t_end = time.time() + 60 * minutes
    G = full(la, lb)
    active = np.argsort(G)[:ACTIVE]
    state = (la.copy(), lb.copy()); phi_true = soft(G); exact = float(G.min())
    best = (exact, la.copy(), lb.copy()); best_phi = (phi_true, la.copy(), lb.copy())
    cur = soft(G[active]); since = 0; accepted = 0; refreshes = 1; trace = [(0.0, exact, phi_true)]
    t0 = time.time()
    while time.time() < t_end:
        a, b = la.copy(), lb.copy()
        for _ in range(int(g.integers(1, 4))):
            M = a if g.random() < 0.5 else b
            i, j = g.integers(6), g.integers(6)
            u = g.random()
            if u < 0.45:
                M[i, j] = np.clip(M[i, j] + g.normal(0, 0.06), 0, 1)
            elif u < 0.75:
                M[i, j] = np.clip(M[i, j] + g.normal(0, 0.25), 0, 1)
            elif u < 0.9:
                M[i, j] = g.choice([0.0, 0.25, 0.5, 0.75, 1.0])
            else:
                M[i, j] = g.uniform(0, 1)
        val = soft(subset(a, b, active))
        since += 1
        if val >= cur - g.exponential(0.0015):
            la, lb, cur = a, b, val; accepted += 1
        if since >= 120 or (accepted >= 25 and since >= 40):
            G = full(la, lb); refreshes += 1
            p = soft(G); e = float(G.min())
            # routes the active set missed: add them, keep the ones that are currently smallest
            cand = np.union1d(active, np.argsort(G)[:ACTIVE // 2])
            active = cand[np.argsort(G[cand])[:int(ACTIVE * 1.5)]]
            if e > best[0]:
                best = (e, la.copy(), lb.copy())
            if p >= phi_true:
                state = (la.copy(), lb.copy()); phi_true = p
                if p > best_phi[0]:
                    best_phi = (p, la.copy(), lb.copy())
            else:                                               # the cheap objective was fooled: go back
                la, lb = state[0].copy(), state[1].copy()
                G = None
            cur = soft(subset(la, lb, active)); since = 0; accepted = 0
            trace.append((round(time.time() - t0, 1), e, p))
    return dict(seed=seed, exact=best[0], la=best[1].tolist(), lb=best[2].tolist(), phi=best_phi[0],
                la_phi=best_phi[1].tolist(), lb_phi=best_phi[2].tolist(), refreshes=refreshes, trace=trace[-6:])


if __name__ == "__main__":
    if sys.argv[1] == "profile":
        init()
        g = np.random.default_rng(9002)
        la, lb = g.uniform(0, 1, (2, 6, 6))
        t = time.time(); G = full(la, lb); dt = time.time() - t
        print(f"full enumeration: {dt:.1f} s; smallest excess {G.min():.5f}; relabellings with zero excess: {(G <= 1e-9).sum()};"
              f" mean of the {M_SOFT} smallest: {soft(G):.5f}; quantiles 1e-5, 1e-4, 1e-3, 1e-2, 0.5: "
              + ", ".join(f"{np.quantile(G, q):.3f}" for q in (1e-5, 1e-4, 1e-3, 1e-2, 0.5)))
        act = np.argsort(G)[:ACTIVE]
        t = time.time(); v = soft(subset(la, lb, act)); print(f"active-set evaluation ({ACTIVE} relabellings): {time.time() - t:.2f} s, value {v:.5f}")
        g = np.random.default_rng(1)
        la, lb = g.uniform(0, 1, (2, 6, 6)); G = full(la, lb)
        print(f"another random input: smallest {G.min():.5f}; zero-excess relabellings {(G <= 1e-9).sum()}; mean of the {M_SOFT} smallest {soft(G):.5f}")
        sys.exit()
    minutes = float(sys.argv[2]); out = Path(sys.argv[3])
    starts = json.loads(Path(sys.argv[4]).read_text()) if len(sys.argv) > 4 else []
    tasks = [(700 + i, minutes, (starts[i % len(starts)] if starts else "s9002") if i % 2 == 0 else None) for i in range(12)]
    with Pool(12, initializer=init) as pool:
        res = pool.map(chain, tasks, chunksize=1)
    res.sort(key=lambda d: -d["exact"])
    for d in res:
        print(f"seed {d['seed']}: best exact smallest-excess {d['exact']:.4f} of the spread; best soft objective {d['phi']:.4f};"
              f" full enumerations {d['refreshes']}; last steps (s, exact, soft) {[(t, round(e, 4), round(p, 4)) for t, e, p in d['trace'][-3:]]}")
    out.write_text(json.dumps(res))
    print("best input: A exponents", np.round(np.array(res[0]["la"]), 3).tolist())
    print("            B exponents", np.round(np.array(res[0]["lb"]), 3).tolist())
