"""Reproduce the exact-reference Strassen accuracy study and its figures."""

import argparse
import csv
import math
import os
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from statistics import median

if __name__ == "__main__":
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                     "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np


SIZE = 32
DEPTHS = (0, 1, 2, 3)
SEEDS = tuple(range(7401, 7410))
EXPONENTS = (0, 4, 8, 12, 16, 20)
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results"
METRICS = ("cw_max", "cw_nw_max", "cw_ne_max", "cw_sw_max", "cw_se_max",
           "fro_relative", "output_relative_max")


def integer_grid(matrix):
    """Return Python integers Z and exponent e with matrix = Z / 2**e."""
    ratios = [float(x).as_integer_ratio() for x in matrix.flat]
    exponent = max(den.bit_length() - 1 for _, den in ratios)
    integers = [num << (exponent - (den.bit_length() - 1)) for num, den in ratios]
    return np.array(integers, dtype=object).reshape(matrix.shape), exponent


def ratio(numerator, denominator):
    if denominator:
        return numerator / denominator
    return 0.0 if numerator == 0 else math.inf


@dataclass
class Oracle:
    product: np.ndarray
    magnitude: np.ndarray
    exponent: int

    @classmethod
    def from_inputs(cls, a, b):
        za, ea = integer_grid(a)
        zb, eb = integer_grid(b)
        # Object-array matmul performs Python integer multiplications and additions.
        return cls(za @ zb, abs(za) @ abs(zb), ea + eb)

    def evaluate(self, candidate):
        zc, ec = integer_grid(candidate)
        exponent = max(ec, self.exponent)
        exact_scale = 1 << (exponent - self.exponent)
        exact = self.product * exact_scale
        denominator = self.magnitude * exact_scale
        error = abs(zc * (1 << (exponent - ec)) - exact)
        cw = np.array([ratio(x, y) for x, y in zip(error.flat, denominator.flat)],
                      dtype=float).reshape(candidate.shape)
        mid = candidate.shape[0] // 2
        metrics = {
            "cw_max": cw.max(),
            "cw_nw_max": cw[:mid, :mid].max(),
            "cw_ne_max": cw[:mid, mid:].max(),
            "cw_sw_max": cw[mid:, :mid].max(),
            "cw_se_max": cw[mid:, mid:].max(),
            "fro_relative": math.sqrt(ratio((error * error).sum(), (exact * exact).sum())),
            "output_relative_max": max(ratio(x, abs(y)) for x, y in zip(error.flat, exact.flat)),
            "exact_entries": int((error == 0).sum()),
            "zero_products": int((exact == 0).sum()),
            "zero_magnitudes": int((denominator == 0).sum()),
        }
        return metrics, cw


def case_inputs(x, y, family, q):
    half = np.zeros(x.shape[0], dtype=np.int32)
    half[x.shape[0] // 2:] = q
    if family == "outside":
        return np.ldexp(x, half[:, None]), np.ldexp(y, half[None, :])
    if family == "inner":
        return np.ldexp(x, half[None, :]), np.ldexp(y, -half[:, None])
    if family == "control" and q == 0:
        return x, y
    raise ValueError("unknown family or nonzero exponent for control")


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def oracle_checks():
    """Cross-check all reported error metrics against direct rational scalar loops."""
    rng = np.random.Generator(np.random.PCG64(981))
    for dtype in (np.float32, np.float64):
        x = rng.uniform(-1, 1, (6, 6)).astype(dtype)
        y = rng.uniform(-1, 1, (6, 6)).astype(dtype)
        for family in ("inner", "outside"):
            a, b = case_inputs(x, y, family, 17)
            z = a @ b
            oracle = Oracle.from_inputs(a, b)
            metrics, cw = oracle.evaluate(z)
            errors, products, out = [], [], []
            for i, j in np.ndindex(z.shape):
                terms = [Fraction(float(a[i, k])) * Fraction(float(b[k, j]))
                         for k in range(a.shape[1])]
                p = sum(terms)
                d = sum(abs(t) for t in terms)
                err = abs(Fraction(float(z[i, j])) - p)
                assert Fraction(oracle.product[i, j], 1 << oracle.exponent) == p
                assert Fraction(oracle.magnitude[i, j], 1 << oracle.exponent) == d
                assert cw[i, j] == float(err / d)
                errors.append(err)
                products.append(p)
                out.append(float(err / abs(p)))
            relative_fro = math.sqrt(float(sum(e**2 for e in errors) / sum(p**2 for p in products)))
            assert metrics["fro_relative"] == relative_fro
            assert metrics["output_relative_max"] == max(out)
            assert metrics["exact_entries"] == errors.count(0)
    # The exact (1 + 2^-52)^2 has a 2^-104 term lost if the reference is first rounded.
    a = np.diag([1.0 + 2.0**-52, 0.0])
    oracle = Oracle.from_inputs(a, a)
    z = a @ a
    metrics, cw = oracle.evaluate(z)
    assert cw[0, 0] == float(Fraction(1, (2**52 + 1)**2))
    assert metrics["zero_products"] == 3 and metrics["exact_entries"] == 3
    assert cw[1, 1] == 0
    z[1, 1] = np.nextafter(0.0, 1.0)
    metrics, cw = oracle.evaluate(z)
    assert cw[1, 1] == math.inf and metrics["output_relative_max"] == math.inf
    # Exact cancellation with a positive magnitude denominator and a spurious output.
    a = np.array([[1., 1.], [0., 0.]])
    b = np.array([[1., 0.], [-1., 0.]])
    metrics, cw = Oracle.from_inputs(a, b).evaluate(np.array([[1., 0.], [0., 0.]]))
    assert cw[0, 0] == 0.5 and math.isinf(metrics["fro_relative"])
    assert math.isinf(metrics["output_relative_max"])


def pattern_trial(seed, x, y, shifts, pattern, controls):
    """Test covariance of aligned kernel coordinates at depth two."""
    from algorithms import multiply

    a, b = np.ldexp(x, shifts[:, None]), np.ldexp(y, shifts[None, :])
    oracle = Oracle.from_inputs(a, b)
    line = {"seed": seed, "n": SIZE, "dtype": x.dtype.name, "q": 12,
            "depth": 2, "pattern": pattern}
    for balanced in (False, True):
        z = multiply(a, b, depth=2, balance=balanced)
        expected = np.ldexp(controls[2, balanced], shifts[:, None] + shifts[None, :])
        different = z.view(np.uint64) != expected.view(np.uint64)
        metrics, _ = oracle.evaluate(z)
        label = "balanced" if balanced else "plain"
        for metric in ("cw_max", "cw_ne_max", "cw_sw_max"):
            line[f"{label}_{metric}"] = metrics[metric]
        line[f"{label}_all_differences"] = int(different.sum())
        if not balanced:
            half = SIZE // 2
            line["plain_ne_differences"] = int(different[:half, half:].sum())
            line["plain_sw_differences"] = int(different[half:, :half].sum())
    return line


def run_study(outdir):
    from algorithms import multiply

    raw, maps, covariance, bridge = [], [], [], []
    pattern_rows = []
    alternating = np.zeros(SIZE, dtype=np.int32)
    alternating[1::2] = 12
    irregular = np.zeros(SIZE, dtype=np.int32)
    pattern_rng = np.random.Generator(np.random.PCG64(9851))
    irregular[pattern_rng.choice(SIZE, SIZE // 2, replace=False)] = 12
    cases = [("control", 0)] + [(f, q) for f in ("outside", "inner") for q in EXPONENTS[1:]]
    for seed in SEEDS:
        rng = np.random.Generator(np.random.PCG64(seed))
        x0, y0 = rng.uniform(-1, 1, size=(2, SIZE, SIZE))
        for dtype in (np.float32, np.float64):
            x, y = x0.astype(dtype), y0.astype(dtype)
            controls = {}
            plain_offdiag = {}
            for family, q in cases:
                a, b = case_inputs(x, y, family, q)
                oracle = Oracle.from_inputs(a, b)
                for depth in DEPTHS:
                    for balanced in ((False,) if depth == 0 else (False, True)):
                        z = multiply(a, b, depth=depth, balance=balanced)
                        assert z.shape == x.shape and z.dtype == x.dtype
                        if depth and family == "control":
                            controls[depth, balanced] = z
                        if depth and family == "outside":
                            shifts = np.zeros(SIZE, dtype=np.int32)
                            shifts[SIZE // 2:] = q
                            output_shifts = shifts[:, None] + shifts[None, :]
                            expected = np.ldexp(controls[depth, balanced], output_shifts)
                            bits = np.uint32 if dtype == np.float32 else np.uint64
                            different = z.view(bits) != expected.view(bits)
                            if balanced:
                                covariance.append({"seed": seed, "n": SIZE, "dtype": x.dtype.name,
                                                   "q": q, "depth": depth, "entries": z.size,
                                                   "bitwise_differences": int(different.sum()),
                                                   "plain_offdiag_entries": SIZE**2 // 2,
                                                   "plain_offdiag_differences": plain_offdiag[q, depth]})
                                assert not different.any() and not plain_offdiag[q, depth], covariance[-1]
                            else:
                                # Each term of C12 and C21 carries exactly one factor 2**q.
                                plain_offdiag[q, depth] = int(different[output_shifts == q].sum())
                        metrics, cw = oracle.evaluate(z)
                        raw.append({"seed": seed, "n": SIZE, "dtype": x.dtype.name,
                                    "family": family, "q": q, "depth": depth,
                                    "balanced": int(balanced), **metrics})
                        if (seed == SEEDS[0] and dtype == np.float64 and family == "outside"
                                and q == 12 and depth == 2):
                            for i, j in np.ndindex(z.shape):
                                maps.append({"seed": seed, "n": SIZE, "dtype": x.dtype.name,
                                             "family": family, "q": q, "depth": depth,
                                             "balanced": int(balanced), "row": i, "col": j,
                                             "cw": cw[i, j]})
            # Direct two-band bridge to the 2023 report. The non-dyadic scaling
            # can round, so the oracle is rebuilt from both scaled input arrays.
            factors = np.ones(SIZE, dtype=dtype)
            factors[SIZE // 2:] = 100
            a, b = x * factors[:, None], y * factors[None, :]
            oracle = Oracle.from_inputs(a, b)
            for depth, balanced in ((0, False), (2, False), (2, True)):
                metrics, _ = oracle.evaluate(multiply(a, b, depth=depth, balance=balanced))
                bridge.append({"seed": seed, "n": SIZE, "dtype": x.dtype.name, "m": 100,
                               "depth": depth, "balanced": int(balanced), **metrics})
            if dtype == np.float64:
                for name, shifts in (("alternating", alternating), ("irregular", irregular)):
                    pattern_rows.append(pattern_trial(seed, x, y, shifts, name, controls))
    write_rows(outdir / "accuracy_raw.csv", raw)
    write_rows(outdir / "accuracy_map.csv", maps)
    write_rows(outdir / "accuracy_covariance.csv", covariance)
    write_rows(outdir / "accuracy_m100.csv", bridge)
    write_rows(outdir / "accuracy_patterns.csv", pattern_rows)
    groups = defaultdict(list)
    keys = ("n", "dtype", "family", "q", "depth", "balanced")
    for r in raw:
        groups[tuple(r[k] for k in keys)].append(r)
    summary = []
    for key, rows in groups.items():
        line = dict(zip(keys, key))
        line["seeds"] = len(rows)
        for name in METRICS:
            values = [r[name] for r in rows]
            line[name + "_median"] = median(values)
        line["cw_max_min"] = min(r["cw_max"] for r in rows)
        line["cw_max_max"] = max(r["cw_max"] for r in rows)
        summary.append(line)
    write_rows(outdir / "accuracy_summary.csv", summary)


def make_figures(outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.ticker import LogLocator

    with (outdir / "accuracy_summary.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with (outdir / "accuracy_map.csv").open(encoding="utf-8") as f:
        map_rows = list(csv.DictReader(f))
    colors = ("#27364b", "#bd4228", "#007969")
    fig, axes = plt.subplots(2, 2, figsize=(9.3, 6.1), sharex=True, sharey=True)
    for i, dtype in enumerate(("float32", "float64")):
        u = np.finfo(np.dtype(dtype)).eps / 2
        for j, title in enumerate(("outside", "inner")):
            ax = axes[i, j]
            for (d, b, label, marker, style), color in zip(
                    ((0, 0, "GEMM", "s", "--"), (2, 0, "Strassen", "o", "-"),
                     (2, 1, "Balanced Strassen", "^", ":")), colors):
                part = [r for r in rows if r["dtype"] == dtype and r["family"] in (title, "control")
                        and int(r["depth"]) == d and int(r["balanced"]) == b]
                part.sort(key=lambda r: int(r["q"]))
                q = [int(r["q"]) for r in part]
                v = [float(r["cw_max_median"]) / float(u) for r in part]
                # Small offsets keep coincident inner-family curves visible.
                offset = {0: -0.23, 1: 0.0, 2: 0.23}
                k = 0 if d == 0 else b + 1
                ax.plot(np.array(q) + offset[k], v, color=color, marker=marker,
                        linestyle=style, markersize=5, linewidth=1.6,
                        label=label, markerfacecolor="white", markeredgewidth=1.2)
            ax.set_yscale("log")
            ax.grid(True, which="major", color="#d5dbe1", linewidth=0.65, zorder=0)
            ax.yaxis.set_major_locator(LogLocator(base=10, numticks=7))
            ax.set_xticks(EXPONENTS)
            ax.set_xlim(-1.2, 21.2)
            if i == 0:
                ax.set_title(("Outside row and column scaling", "Reciprocal inner scaling")[j])
            if j == 0:
                ax.set_ylabel(("Binary32" if i == 0 else "Binary64") + "\n" + r"Median $\eta_{\max}/u$")
            if i == 1:
                ax.set_xlabel(r"Scale exponent $q$   ($m=2^q$)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle("32 × 32 products, depth 2, nine paired seeds", y=1.00, fontsize=12)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.965),
               ncol=3, frameon=False)
    fig.subplots_adjust(top=0.86, bottom=0.11, left=0.095, right=0.98, wspace=0.12, hspace=0.19)
    fig.savefig(outdir / "accuracy_sweep.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    n = int(map_rows[0]["n"])
    u = np.finfo(np.float64).eps / 2
    maps = np.empty((2, n, n))
    for r in map_rows:
        maps[int(r["balanced"]), int(r["row"]), int(r["col"])] = float(r["cw"])
    with np.errstate(divide="ignore"):
        logs = np.log10(maps / u)
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.55), sharey=True, layout="constrained")
    fig.suptitle("Outside scaling, m = 4096, binary64, depth 2, seed 7401", fontsize=11)
    for j, ax in enumerate(axes):
        im = ax.imshow(np.clip(logs[j], -2, 8), cmap="viridis", norm=Normalize(-2, 8),
                       interpolation="nearest", origin="upper")
        ax.axvline(n / 2 - 0.5, color="white", linewidth=0.75)
        ax.axhline(n / 2 - 0.5, color="white", linewidth=0.75)
        ax.set_xticks([0, 7, 15, 23, 31], [1, 8, 16, 24, 32])
        ax.set_yticks([0, 7, 15, 23, 31], [1, 8, 16, 24, 32])
        ax.set_xlabel("Output column")
        ax.set_title(("Strassen", "Balanced Strassen")[j])
    axes[0].set_ylabel("Output row")
    bar = fig.colorbar(im, ax=axes, shrink=0.88, extend="both", ticks=[-2, 0, 2, 4, 6, 8])
    bar.set_label(r"$\log_{10}(\eta_{ij}/u)$")
    fig.savefig(outdir / "accuracy_map.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT, help="directory for tables and PNGs")
    parser.add_argument("--check-only", action="store_true", help="run exact-oracle self-checks only")
    parser.add_argument("--plot-only", action="store_true", help="replot the saved tables")
    args = parser.parse_args()
    oracle_checks()
    if args.check_only:
        print("Exact-reference checks passed.")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.plot_only:
        run_study(args.out)
    make_figures(args.out)
    print(f"Accuracy tables and figures in {args.out}")


if __name__ == "__main__":
    main()
