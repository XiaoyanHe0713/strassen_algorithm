"""Look at the shape of the archived result files (data only; nothing imported from the archive)."""
import csv
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
res = root / "results"


def read(name):
    with (res / name).open(encoding="utf-8", newline="") as h:
        return list(csv.DictReader(h))


for name, cols in (("controls_wide.csv", ("scaling", "word")), ("controls_wide_summary.csv", ("scaling",)),
                   ("controls_ballard_examples.csv", ("example", "scaling", "word", "entry")),
                   ("scalar_trials.csv", ("method", "width")), ("gauge_sweep.csv", ("dtype", "inner_swap")),
                   ("pipeline_baseline_summary.csv", ("scaling", "word")), ("pipeline_variants.csv", ("variant", "scaling"))):
    rows = read(name)
    print(name, len(rows), {c: sorted({r[c] for r in rows}) for c in cols})

print()
for r in read("controls_wide_summary.csv"):
    if r["word"] in ("ABC", "BAC", "GEMM"):
        print("  wide", r["scaling"], r["word"], r["seeds"], r["median_eta"], r["peak_eta"])
print()
for r in read("pipeline_baseline_summary.csv"):
    if r["scaling"] in ("none", "dyadic_OI4", "ballard_OI4") or r["word"] == "GEMM":
        print("  base", r["matrix"], r["scaling"], r["word"], r["panels"], r["max_eta"], r["structural_zeros"], r["leaks"])
print()
print("data dir:", [p.name for p in (root / "data").iterdir()] if (root / "data").exists() else "MISSING")
for p in sorted((root / "pipeline-data" / "frozen").glob("*.npz"))[:1] + sorted((root / "pipeline-data" / "frozen").glob("west0067-036*")):
    with np.load(p, allow_pickle=False) as z:
        print(p.name, {k: (z[k].shape, str(z[k].dtype)) for k in z.files})
print((res / "pipeline_inputs.json").read_text(encoding="utf-8")[:2500])
