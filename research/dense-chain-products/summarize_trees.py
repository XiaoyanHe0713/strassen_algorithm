"""Summarize observed accuracy over the complete interval hypergraph."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean, median


def summarize(path):
    data=json.loads(path.read_text())
    trees=data["tree_labels"]
    assert len(trees)==429 and len({json.dumps(t) for t in trees})==429
    def leaves(t):
        return [t] if isinstance(t,int) else leaves(t[0])+leaves(t[1])
    assert all(leaves(t)==list(range(8)) for t in trees)
    result={}
    for n in (512,1024):
        rows=[r for r in data["trials"] if r["n"]==n]
        assert len(rows)==27 and all(len(r["errors"])==429 for r in rows)
        assert all(abs(r["methods"]["rms_tree"]["error"][0]-r["errors"][r["chosen"]])<1e-10 for r in rows)
        passes=[[e<=1e-4 for e in r["errors"]] for r in rows]
        counts=[sum(col) for col in zip(*passes)]
        result[n]=dict(cases=len(rows),one_tree_all=sum(x==len(rows) for x in counts),
            best_fixed_successes=max(counts),oracle_successes=sum(any(p) for p in passes),
            heuristic_successes=sum(p[r["chosen"]] for r,p in zip(rows,passes)),
            no_success_by_family=dict(Counter(r["family"] for r,p in zip(rows,passes) if not any(p))),
            max_best_tree_error=max(min(r["errors"]) for r in rows),
            mean_median_ms={m:1000*mean(median(r["methods"][m]["seconds"]) for r in rows)
                            for m in rows[0]["methods"]})
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    report=json.dumps(summarize(args.input),indent=2)
    args.output.write_text(report+"\n",encoding="utf-8")
    print(report)
