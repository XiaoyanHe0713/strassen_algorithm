"""Audit outcomes and reconstruct equal-case total times from paired trials."""
import argparse
import json
import math
from pathlib import Path
from statistics import median


def summarize(group, tolerance):
    keys = set.intersection(*(set(row["methods"]) for row in group))
    result = {}
    for key in sorted(keys):
        if "@" in key and float(key.split("@")[1]) != tolerance:
            continue
        entries = [row["methods"][key] for row in group]
        errors = [v for e in entries for v in e["error"] if v is not None]
        result[key] = dict(sum_median_ms=1000 * sum(median(e["seconds"]) for e in entries),
                           failed_cases=sum(any(v is None or v > tolerance for v in e["error"])
                                            for e in entries),
                           abstentions=sum(v is None for e in entries for v in e["error"]),
                           max_error=max(errors, default=None))
    return result


def summarize_file(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    result = {}
    for split in sorted({row["split"] for row in data["trials"]}):
        by_size = {}
        for n in sorted({row["n"] for row in data["trials"]}):
            group = [row for row in data["trials"] if row["split"] == split and row["n"] == n]
            if not group:
                continue
            if len({row["spec"]["id"] for row in group}) != len(group):
                raise ValueError("duplicated case")
            for row in group:
                for entry in row["methods"].values():
                    if (len(entry["seconds"]) != data["randomized_rounds"]
                        or len(entry["error"]) != data["randomized_rounds"]
                        or not all(math.isfinite(t) and t > 0 for t in entry["seconds"])
                        or not all(e is None or (math.isfinite(e) and e >= 0) for e in entry["error"])):
                        raise ValueError("incomplete or nonfinite record")
            by_size[n] = {str(tol):summarize(group,tol) for tol in data["tolerances"]}
        result[split] = by_size
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    summary=summarize_file(args.report)
    if args.output:
        args.output.write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    for split,by_size in summary.items():
        for n,by_tol in by_size.items():
            for tol,methods in by_tol.items():
                good=sorted((v["sum_median_ms"],k) for k,v in methods.items() if not v["failed_cases"])
                print(split,n,tol," | ".join(f"{k} {ms:.2f}" for ms,k in good[:7]))
