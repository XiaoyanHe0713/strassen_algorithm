"""Does zero-padding to 6x6 rescue EVERY 4x4 obstruction?

Part 1: draw random 4x4 inputs, keep those with no zero-excess relabelling at 4x4 (exact, 864 routes), and
        decide the padded problem exactly (864,000 routes, early exit).
Part 2: adversarial search for a 4x4 input that stays obstructed after padding.  Objective: smallest excess
        over the 6,912 relabellings that put three real labels in one half and one real label plus the two
        pads in the other ("3+1 splits"); survivors are then checked against all 864,000.
Usage: pad_random.py samples_per_process anneal_steps
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cyclegap import CycleSolver
from embed6 import pairings
from pad6 import BIG, gaps, task as full_task
from probe import Sampler

C = None
S = None
SUB = None


def init():
    global C, S, SUB
    C = CycleSolver(2); S = Sampler(3)
    K = pairings(3)
    ok = [k for k in K if ({4, 5} <= set(k[0].tolist()) and k[0].tolist().index(4) < k[0].tolist().index(5))
          or ({4, 5} <= set(k[1].tolist()) and k[1].tolist().index(4) < k[1].tolist().index(5))]
    K = np.array(ok)
    R = np.array([k for k in K if 0 in k[0]])
    idx = np.array([(a, b, c) for a in range(len(R)) for b in range(len(K)) for c in range(len(K))])
    SUB = (R[idx[:, 0]], K[idx[:, 1]], K[idx[:, 2]])


def padded(la4, lb4):
    la = np.full((6, 6), -BIG); lb = np.full((6, 6), -BIG)
    la[:4, :4] = la4; lb[:4, :4] = lb4
    m = np.full((6, 6), BIG); m[:4, :4] = (la4[:, :, None] + lb4[None, :, :]).max(axis=1)
    return la, lb, m


def f_sub(la4, lb4):
    la, lb, m = padded(la4, lb4)
    return float(gaps(S, la, lb, m, *SUB).min())


def part1(task):
    kind, seed, count = task
    g = np.random.default_rng(seed)
    out = []; tested = 0
    for _ in range(count):
        if kind == "uniform logs":
            la, lb = g.uniform(0, 1, (2, 4, 4))
        else:
            la, lb = g.integers(0, 9, (2, 4, 4)).astype(float)
        tested += 1
        f4 = float(C.gaps(la, lb).min())
        if f4 > 1e-9:
            fs = f_sub(la, lb)
            if fs > 1e-9:
                _, fs, _, _ = full_task(("", la, lb))
            out.append((f4, fs, la.tolist(), lb.tolist()))
    return kind, tested, out


def anneal(task):
    seed, steps, levels = task
    g = np.random.default_rng(seed)
    la, lb = g.integers(0, levels, (2, 4, 4)).astype(float)
    cur = f_sub(la, lb); best = (cur, la.copy(), lb.copy())
    for it in range(steps):
        a, b = la.copy(), lb.copy()
        for _ in range(int(g.integers(1, 3))):
            M = a if g.random() < 0.5 else b
            M[g.integers(4), g.integers(4)] = g.integers(0, levels)
        val = f_sub(a, b)
        T = 0.3 * (1 - it / steps) + 0.01
        if val >= cur or g.random() < np.exp((val - cur) / T):
            la, lb, cur = a, b, val
            if cur > best[0]:
                best = (cur, la.copy(), lb.copy())
    full = None
    if best[0] > 1e-9:
        _, full, _, _ = full_task(("", best[1], best[2]))
    return seed, levels, best[0], full, best[1].tolist(), best[2].tolist()


if __name__ == "__main__":
    count, steps = int(sys.argv[1]), int(sys.argv[2])
    with Pool(12, initializer=init) as pool:
        res = pool.map(part1, [(k, 500 + i, count) for i in range(6) for k in ("uniform logs", "integers 0..8")], chunksize=1)
        for kind in ("uniform logs", "integers 0..8"):
            rows = [r for r in res if r[0] == kind]
            obs = [o for r in rows for o in r[2]]
            still = [o for o in obs if o[1] > 1e-9]
            print(f"{kind}: {sum(r[1] for r in rows)} random 4x4 inputs; obstructed at 4x4: {len(obs)}; of these still obstructed after padding to 6x6: {len(still)}", flush=True)
            for o in still[:3]:
                print(f"   4x4 excess {o[0]:.3f}, padded excess {o[1]:.3f}: A {np.round(o[2], 3).tolist()} B {np.round(o[3], 3).tolist()}")
        res = pool.map(anneal, [(900 + i, steps, lv) for i in range(6) for lv in (4, 9)], chunksize=1)
        for seed, lv, sub, full, la, lb in sorted(res, key=lambda r: -r[2]):
            print(f"adversarial search, levels 0..{lv - 1}, seed {seed}: best smallest-excess over 3+1 splits {sub:.3f};"
                  f" over all 864,000 padded relabellings: {'not needed' if full is None else f'{full:.3f}'}")
            if full is not None and full > 1e-9:
                print("   PADDED OBSTRUCTION: A", la, "B", lb)
