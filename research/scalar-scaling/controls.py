"""Reproduce the earlier wide input and Ballard et al., Section 6.4, Example 17."""

import argparse
from fractions import Fraction
from itertools import permutations
from pathlib import Path
from statistics import median

import numpy as np
from threadpoolctl import threadpool_limits

from kernel import multiply
from oracle import errors, exact_reference, write_rows
from scaling import scale_pair


WORDS = tuple(map("".join, permutations("ABC"))) + ("",)
STEP_ORDERS = [("O", "O"), ("I", "I"), ("OI1", "OI"), ("IO1", "IO"),
               ("OI4", "OI" * 4), ("IO4", "IO" * 4)]
PROTOCOLS = [(f"{mode}_{name}", steps, mode) for mode in ("dyadic", "ballard")
             for name, steps in STEP_ORDERS]


def preparations(a, b, row=None, col=None):
    yield "none", scale_pair(a, b)
    if row is not None:
        yield "known", scale_pair(a, b, mode="known", row_exponents=row, col_exponents=col)
    for name, steps, mode in PROTOCOLS:
        yield name, scale_pair(a, b, steps, mode)


def wide(out):
    m, k, n = 24, 24, 96
    row = 12 * (np.arange(m) >= m // 2).astype(int)
    col = 12 * (np.arange(n) >= n // 2).astype(int)
    trials = []
    for seed in range(8101, 8110):
        rng = np.random.default_rng(seed)
        a = np.ldexp(rng.uniform(-1, 1, (m, k)), row[:, None])
        b = np.ldexp(rng.uniform(-1, 1, (k, n)), col[None, :])
        reference = exact_reference(a, b)
        for name, s in preparations(a, b, row, col):
            local = exact_reference(s.a, s.b)
            for word in WORDS:
                core = multiply(s.a, s.b, word)
                answer = s.restore(core)
                eta, fro = errors(answer, reference)
                local_eta, local_fro = errors(core, local)
                trials.append(dict(seed=seed, scaling=name, word=word or "GEMM",
                                   eta_max=eta.max(), relative_fro=fro,
                                   scaled_eta_max=local_eta.max(), scaled_relative_fro=local_fro))
    write_rows(out / "controls_wide.csv", trials)
    sums = []
    for name, _ in preparations(a, b, row, col):
        for word in [w or "GEMM" for w in WORDS]:
            group = [r for r in trials if r["scaling"] == name and r["word"] == word]
            sums.append(dict(scaling=name, word=word, seeds=len(group),
                             median_eta=median(r["eta_max"] for r in group),
                             peak_eta=max(r["eta_max"] for r in group),
                             median_fro=median(r["relative_fro"] for r in group)))
    write_rows(out / "controls_wide_summary.csv", sums)


def entry_stats(z, reference, target):
    exact, mag, e = reference
    c = Fraction(int(exact[target]), 1 << e)
    g = Fraction(int(mag[target]), 1 << e)
    err = abs(Fraction.from_float(float(z[target])) - c)
    return float(err), float(err / abs(c)), float(err / g)


def examples(out):
    trials = []
    for number in (17, 15):
        for q in (*range(1, 81), 100, 120):
            z = 2.0 ** -q
            if number == 17:
                a = b = np.array([[1., z], [z, 1.]])
                target = (0, 1)
            else:
                a, b = np.array([[1., 1/z], [1., 1.]]), np.array([[z, 1.], [z, 1.]])
                target = (1, 0)
            reference = exact_reference(a, b)
            for name, s in preparations(a, b):
                local = exact_reference(s.a, s.b)
                for word in ("S", ""):
                    core = multiply(s.a, s.b, word)
                    restored = s.restore(core)
                    mae, relative, eta = entry_stats(restored, reference, target)
                    local_mae, local_relative, local_eta = entry_stats(core, local, target)
                    all_eta, fro = errors(restored, reference)
                    if number == 17:
                        assert np.array_equal(a, s.a) and np.array_equal(b, s.b)
                        expected = 2*z if word == "" or q <= 52 else (z if q == 53 else 0.)
                        if restored[target] != expected:
                            raise ArithmeticError((number, q, name, word, restored[target], expected))
                    trials.append(dict(example=number, q=q, scaling=name, word=word or "GEMM",
                                       entry="12" if number == 17 else "21", z=z,
                                       target_exact=2*z, target_computed=restored[target],
                                       target_abs_error=mae, target_relative_error=relative,
                                       target_eta=eta, eta_max=all_eta.max(), relative_fro=fro,
                                       scaled_target_abs_error=local_mae,
                                       scaled_target_relative_error=local_relative, scaled_target_eta=local_eta))
    write_rows(out / "controls_ballard_examples.csv", trials)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("results"))
    parser.add_argument("--case", choices=("all", "wide", "examples"), default="all")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1, user_api="blas"):
        if args.case in ("all", "examples"):
            examples(args.out)
        if args.case in ("all", "wide"):
            wide(args.out)
