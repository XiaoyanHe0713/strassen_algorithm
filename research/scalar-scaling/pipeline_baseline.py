"""Replay GEMM and one-level Strassen on fixed LU updates in original units."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np
from threadpoolctl import threadpool_limits

from controls import preparations
from kernel import multiply
from oracle import errors, exact_reference, integer_grid
from pipeline import DEFAULT_OUT, ROOT, control_shifts, digest, write_csv


def exact_update(trailing, product_ref):
    product, magnitude, product_bits = product_ref
    entries, trailing_bits = integer_grid(trailing)
    bits = max(product_bits, trailing_bits)
    entries = entries * (1 << (bits-trailing_bits))
    product = product * (1 << (bits-product_bits))
    magnitude = magnitude * (1 << (bits-product_bits))
    difference = entries - product
    active = difference != 0
    # Conditioning of the final subtraction, given an exact local product.
    numer = abs(entries[active]) + abs(product[active])
    denom = abs(difference[active])
    cancellation = np.asarray(numer / denom, dtype=float) if np.any(active) else np.array([])
    cancellation_peak = float(np.max(cancellation)) if cancellation.size else ""
    return (difference, abs(entries) + magnitude, bits), cancellation_peak


def metrics(z, reference):
    _, magnitude, _ = reference
    active = magnitude != 0
    eta, fro = errors(z, reference)
    zero = ~active
    return dict(eta_positive_max=float(eta[active].max()) if active.any() else "",
                fro=fro, structural_zeros=int(zero.sum()),
                leaked_zeros=int(np.count_nonzero(z[zero])),
                leak_abs_max=float(np.abs(z[zero]).max()) if zero.any() else 0.)


def load_update(row, frozen):
    with np.load(frozen / (row["panel_id"] + ".npz"), allow_pickle=False) as data:
        a, b, c = (data[key] for key in ("left", "right", "trailing"))
    for operand, key in ((a, "left"), (b, "right"), (c, "trailing")):
        if digest(operand) != row[key + "_sha256"]:
            raise ValueError(f"{row['panel_id']} {key}: frozen operand differs from manifest")
    return a, b, c


def replay(frozen, manifest, out):
    trials = []
    with manifest.open(encoding="utf-8") as stream:
        panels = list(csv.DictReader(stream))
    with threadpool_limits(limits=1, user_api="blas"):
        for panel in panels:
            a, b, c = load_update(panel, frozen)
            product_ref = exact_reference(a, b)
            update_ref, cancellation = exact_update(c, product_ref)
            r = s = None
            if panel["matrix"] == "graded":
                r = np.zeros(a.shape[0], dtype=int)
                stop = int(panel["stop"])
                s = control_shifts(stop + b.shape[1])[stop:]
            for label, scaled in preparations(a, b, r, s):
                for word in ("", "S"):
                    answer = scaled.restore(multiply(scaled.a, scaled.b, word))
                    local = metrics(answer, product_ref)
                    final = metrics(c - answer, update_ref)
                    trials.append(dict(matrix=panel["matrix"], panel_id=panel["panel_id"],
                                       m=a.shape[0], k=a.shape[1], n=b.shape[1], scaling=label,
                                       word=word or "GEMM", **local,
                                       update_eta_positive_max=final["eta_positive_max"],
                                       update_fro=final["fro"], update_zeros=final["structural_zeros"],
                                       update_leaked_zeros=final["leaked_zeros"],
                                       update_leak_abs_max=final["leak_abs_max"],
                                       subtraction_condition_peak_nonzero=cancellation))
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "pipeline_baseline.csv", trials)
    groups = defaultdict(list)
    for row in trials:
        groups[row["matrix"], row["scaling"], row["word"]].append(row)
    summary = []
    for (matrix, scaling, word), group in groups.items():
        eta = [r["eta_positive_max"] for r in group if r["eta_positive_max"] != ""]
        summary.append(dict(matrix=matrix, scaling=scaling, word=word, panels=len(group),
                            median_eta=median(eta) if eta else "", max_eta=max(eta) if eta else "",
                            structural_zeros=sum(r["structural_zeros"] for r in group),
                            leaks=sum(r["leaked_zeros"] for r in group),
                            max_fro=max(r["fro"] for r in group),
                            max_update_fro=max(r["update_fro"] for r in group)))
    write_csv(out / "pipeline_baseline_summary.csv", summary)
    return trials


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, default=ROOT / "pipeline-data" / "frozen")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_OUT / "pipeline_panels.csv")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    replay(args.frozen, args.manifest, args.out)
