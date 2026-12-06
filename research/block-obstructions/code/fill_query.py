"""Questions about the exact-zero classification.  Usage: fill_query.py fill_classes.json"""
import json
import sys
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    rows = json.loads(Path(sys.argv[1]).read_text())
    is_perm = lambda Z: (np.array(Z).sum(axis=0) == 1).all() and (np.array(Z).sum(axis=1) == 1).all()
    print("obstructed classes with A a permutation pattern:", sum(is_perm(d["za"]) for d in rows),
          "| with B a permutation pattern:", sum(is_perm(d["zb"]) for d in rows))
    kinds = {"A has a zero row": lambda a, b: not a.any(axis=1).all(), "A has a zero column": lambda a, b: not a.any(axis=0).all(),
             "B has a zero row": lambda a, b: not b.any(axis=1).all(), "B has a zero column": lambda a, b: not b.any(axis=0).all()}
    for name, test in kinds.items():
        sel = [d for d in rows if test(np.array(d["za"]), np.array(d["zb"]))]
        print(f"   {name}: {len(sel)} classes, {sum(d['size'] for d in sel)} labelled patterns")
    only_inner = [d for d in rows if np.array(d["za"]).any(axis=1).all() and np.array(d["zb"]).any(axis=0).all()]
    print(f"   A has no zero row and B has no zero column (product has no zero row/column forced by an empty factor row/column): {len(only_inner)} classes,"
          f" {sum(d['size'] for d in only_inner)} labelled patterns")
    nd = [d for d in rows if not d["degenerate"]]
    full = [d for d in nd if d["sym_E"]]
    print(f"no zero row/column anywhere: {len(nd)} classes; of these obstructed for every order of additions: {len(full)},"
          f" labelled {sum(d['size'] for d in full)}; smallest nonzero count {min(d['nnz'] for d in full)}")
    for d in sorted(full, key=lambda d: d["nnz"])[:3]:
        print("   ", d["nnz"], "nonzeros: A", d["za"], "B", d["zb"], "| class size", d["size"], "| most routes filling in one draw", d["most"])
    print("fewest structural zeros in an obstructed pattern:", min(d["zeros"] for d in rows), "| among patterns without zero rows/columns:", min(d["zeros"] for d in nd))
    one = [d for d in nd if d["zeros"] == min(x["zeros"] for x in nd)]
    for d in one[:3]:
        print("   ", d["nnz"], "nonzeros,", d["zeros"], "structural zeros: A", d["za"], "B", d["zb"])
    dens = sorted(nd, key=lambda d: -d["nnz"])[:2]
    for d in dens:
        print("    densest:", d["nnz"], "nonzeros,", d["zeros"], "structural zeros: A", d["za"], "B", d["zb"])
