"""Apply the two prespecified input-only selectors to every frozen panel."""
import argparse
import csv
from pathlib import Path
from statistics import median

import numpy as np
from threadpoolctl import threadpool_limits

from certificate import VARIANTS, diagnostics, peak, variant
from kernel import multiply
from oracle import errors, exact_reference
from pipeline import ROOT, DEFAULT_OUT, write_csv
from pipeline_baseline import exact_update, load_update, metrics
from scaling import scale_pair


def bits_name(bits):
    return "".join(map(str, bits))


def choices(scores, *, magnitude_first=False):
    def key(bits, score_index):
        magnitude, fill = scores[bits][score_index], scores[bits][2]
        return (magnitude, fill, bits) if magnitude_first else (fill, magnitude, bits)
    peak_choice = min(scores, key=lambda b: key(b, 0))
    unsigned_choice = min(scores, key=lambda b: key(b, 1))
    return peak_choice, unsigned_choice


def run(frozen, manifest, out, *, mode="dyadic", sensitivity=False):
    trials, selections = [], []
    with manifest.open(encoding="utf-8") as stream:
        panels = list(csv.DictReader(stream))
    with threadpool_limits(limits=1, user_api="blas"):
        for panel in panels:
            a, b, c = load_update(panel, frozen)
            scaled = scale_pair(a, b, "OI"*4, mode)
            x, y = scaled.a, scaled.b
            scores = {bits: diagnostics(x, y, bits) for bits in VARIANTS}
            peak_choice, unsigned_choice = choices(scores)
            original_ref, scaled_ref = exact_reference(a, b), exact_reference(x, y)
            update_ref, _ = exact_update(c, original_ref)
            by_bits = {}
            for bits in VARIANTS:
                core = variant(x, y, bits)
                if bits == (0, 0, 0) and not np.array_equal(core.view(np.uint64),
                                                          multiply(x, y, "S").view(np.uint64)):
                    raise AssertionError("fixed execution disagrees with baseline")
                answer = scaled.restore(core)
                finite_paths = np.isfinite(variant(x, y, bits, evaluate=peak))
                if np.any((answer != 0) & ~finite_paths):
                    raise AssertionError("nonzero product outside predicted support")
                # A dyadic restoration preserves eta; continuous scaling can round.
                scaled_eta, _ = errors(core, scaled_ref)
                restored_eta, _ = errors(answer, original_ref)
                if mode == "dyadic":
                    np.testing.assert_array_equal(restored_eta, scaled_eta)
                local = metrics(answer, original_ref)
                final = metrics(c - answer, update_ref)
                peak_gap, unsigned_ratio, fill = scores[bits]
                row = dict(matrix=panel["matrix"], panel_id=panel["panel_id"], scaling=mode+"_OI4",
                           m=a.shape[0], k=a.shape[1], n=b.shape[1],
                           variant=bits_name(bits), peak_gap=peak_gap,
                           unsigned_ratio=unsigned_ratio, predicted_fill=fill,
                           **local, update_eta_positive_max=final["eta_positive_max"],
                           update_fro=final["fro"], update_leaked_zeros=final["leaked_zeros"])
                trials.append(row)
                by_bits[bits] = row
            oracle = min(by_bits, key=lambda b: (by_bits[b]["eta_positive_max"], b))
            rules = [("fixed", (0, 0, 0)), ("peak", peak_choice),
                     ("unsigned", unsigned_choice), ("oracle", oracle)]
            if sensitivity:
                peak_first, unsigned_first = choices(scores, magnitude_first=True)
                rules += [("peak_first", peak_first), ("unsigned_first", unsigned_first)]
            for rule, bits in rules:
                v = by_bits[bits]
                selections.append(dict(rule=rule, **v))
    out.mkdir(parents=True, exist_ok=True)
    suffix = "_" + mode + "_sensitivity" if sensitivity else ""
    write_csv(out / f"pipeline_variants{suffix}.csv", trials)
    write_csv(out / f"pipeline_choices{suffix}.csv", selections)
    summary = []
    fixed = {r["panel_id"]: r["eta_positive_max"] for r in selections if r["rule"] == "fixed"}
    for matrix in ["all", *dict.fromkeys(r["matrix"] for r in selections)]:
        for rule in dict.fromkeys(r["rule"] for r in selections):
            group = [r for r in selections if r["rule"] == rule
                     and (r["matrix"] == matrix or matrix == "all")]
            eta = [r["eta_positive_max"] for r in group]
            paired = list(zip(eta, (fixed[r["panel_id"]] for r in group)))
            summary.append(dict(matrix=matrix, scaling=mode+"_OI4", rule=rule, panels=len(group),
                                lower=sum(e < f for e, f in paired),
                                equal=sum(e == f for e, f in paired),
                                higher=sum(e > f for e, f in paired),
                                median_eta=median(eta), max_eta=max(eta),
                                leaks=sum(r["leaked_zeros"] for r in group),
                                max_fro=max(r["fro"] for r in group),
                                max_update_fro=max(r["update_fro"] for r in group)))
    write_csv(out / f"pipeline_rank_summary{suffix}.csv", summary)
    return trials, selections


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, default=ROOT / "pipeline-data" / "frozen")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_OUT / "pipeline_panels.csv")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--sensitivity", action="store_true",
                        help="also compare both OI4 scalings and reversed priority rules post hoc")
    args = parser.parse_args()
    run(args.frozen, args.manifest, args.out)
    if args.sensitivity:
        for mode in ("dyadic", "ballard"):
            run(args.frozen, args.manifest, args.out, mode=mode, sensitivity=True)
