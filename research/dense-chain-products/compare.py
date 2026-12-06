"""Finite-panel paired comparisons. Resample families as intact timing clusters."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
from statistics import median

from analyze import summarize_file


def detail(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    summary = summarize_file(Path(path))
    split = raw["trials"][0]["split"]
    results = {}
    for n, tols in summary[split].items():
        methods = next(iter(tols.values()))
        rows = [r for r in raw["trials"] if r["n"] == int(n)]
        families = sorted({r["spec"]["family"] for r in rows})
        complete = [k for k,v in methods.items() if v["failed_cases"] == 0]
        fixed = [k for k in complete if "@" not in k]
        results[n] = block = {}
        for key in (k for k in methods if "@" in k):
            block[key] = item = dict(routes=dict(Counter(route for row in rows
                for route in row["methods"][key]["routes"])), comparisons={})
            if key not in complete:
                continue
            information = "cap_" if key.startswith("cap_") else "two_" if split == "no-cap" else ""
            simple = [k for k in complete if k.startswith(information) and
                      ("_jump_" in k or k.removeprefix(information).split("@")[0] in
                       ("simple","simple_center","simple_mix3","center_mix3"))]
            # A family total gives equal weight to its cases and sums their medians.
            for group, keys in (("fixed",fixed),("simple",simple)):
                if not keys:
                    continue
                rival = min(keys, key=lambda k: methods[k]["sum_median_ms"])
                def time_by_family(method):
                    return [sum(median(row["methods"][method]["seconds"]) for row in rows
                                if row["spec"]["family"] == family) for family in families]
                a,b = time_by_family(rival),time_by_family(key)
                rng = random.Random(54831)
                boot = []
                for _ in range(2000):
                    indices = rng.choices(range(len(a)),k=len(a))
                    boot.append(sum(a[i] for i in indices)/sum(b[i] for i in indices))
                boot.sort()
                item["comparisons"][group] = dict(rival=rival,ratio=sum(a)/sum(b),
                    family_ratios=dict(zip(families,(ai/bi for ai,bi in zip(a,b)))),
                    family_bootstrap_95=[boot[49],boot[1949]])
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(detail(args.input), indent=2)+"\n", encoding="utf-8")
