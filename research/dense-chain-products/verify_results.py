"""Verify archived source digests, case counts, checks and cross-reference precision."""
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import math

from analyze import summarize_file
from summarize_trees import summarize as summarize_trees


def verify_bundle(root, notebook, raw):
    cells = json.loads((root/notebook).read_text(encoding="utf-8"))["cells"]
    assignments = [statement for cell in cells if cell["cell_type"]=="code"
                   for statement in ast.parse("".join(cell["source"])).body
                   if isinstance(statement,ast.Assign) and isinstance(statement.targets[0],ast.Name)
                   and statement.targets[0].id=="manifest"]
    assert len(assignments)==1
    assert ast.literal_eval(assignments[0].value)==raw["source_sha256"]
    for name,expected in raw["source_sha256"].items():
        source=(root/name).read_text(encoding="utf-8").encode()
        assert hashlib.sha256(source).hexdigest()==expected,name


def verify(root):
    panels = [("screen-t4",32,3),("confirm-t4",54,5),("no-cap-t4",36,3)]
    panels.extend((p.stem,36,3) for p in (root/"results").glob("no-cap-*.json")
                  if p.stem in ("no-cap-l4","no-cap-a100"))
    replay_ids = None
    for name,cases,rounds in panels:
        path = root/"results"/(name+".json")
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        rows = data["trials"]
        assert len(rows) == cases and data["randomized_rounds"] == rounds
        assert len({(r["n"],r["spec"]["id"],r["split"]) for r in rows}) == cases
        assert len({len(r["methods"]) for r in rows}) == 1
        assert Counter(r["n"] for r in rows) == {512:cases//2,1024:cases//2}
        if name.startswith("no-cap-"):
            ids = {(r["n"],r["spec"]["id"],tuple(sorted(r["methods"]))) for r in rows}
            if replay_ids is None:
                replay_ids = ids
            assert replay_ids == ids
        notebook={"screen-t4":"gpu-study.ipynb","confirm-t4":"gpu-confirm.ipynb"}.get(name,"gpu-no-cap.ipynb")
        verify_bundle(root,notebook,data)
        for row in rows:
            if "reference_agreement" in row:
                assert row["reference_agreement"] <= 1e-7
            for k,v in row["methods"].items():
                if "@" in k and name != "screen-t4":
                    assert len(v["routes"]) == rounds
                    assert all((route == "unresolved") == (e is None) for route,e in zip(v["routes"],v["error"]))
        summary = summarize_file(path)
        summary_name={"screen-t4":"screen-summary","confirm-t4":"confirm-summary",
                      "no-cap-t4":"no-cap-summary"}.get(name,name+"-summary")
        archived=json.loads((root/"results"/(summary_name+".json")).read_text())
        for split,sizes in archived.items():
            for n,tols in sizes.items():
                for tau,methods in tols.items():
                    for method,metrics in methods.items():
                        for metric,value in metrics.items():
                            live=summary[split][int(n)][tau][method][metric]
                            assert live==value or (live is not None and value is not None and
                                                   math.isclose(live,value,rel_tol=1e-12)),(name,method,metric)
        print(name,len(rows),"inputs",len(rows[0]["methods"]),"methods",rounds,"rounds")
    caps = json.loads((root/"results"/"caps-t4.json").read_text(encoding="utf-8-sig"))
    confirmed = json.loads((root/"results"/"confirm-t4.json").read_text(encoding="utf-8-sig"))
    assert {(r["n"],r["family"],r["seed"]) for r in caps["trials"]} == {
        (r["n"],r["spec"]["family"],r["spec"]["seed"]) for r in confirmed["trials"]}
    assert all(len(r["factor_bounds"]) == 8 and
               all(math.isfinite(v) and 0 <= v < 5.01 for v in r["factor_bounds"]) for r in caps["trials"])
    verify_bundle(root,"cap-check.ipynb",caps)
    print("Stored-factor cap witnesses",8*len(caps["trials"]))
    treefile = root/"results"/"trees-t4.json"
    tree_raw = json.loads(treefile.read_text())
    verify_bundle(root,"gpu-trees.ipynb",tree_raw)
    values = summarize_trees(treefile)
    assert set(values) == {512,1024}
    print("Exhaustive FP32 tree products",429*len(tree_raw["trials"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path,nargs="?",default=Path(__file__).resolve().parent)
    verify(parser.parse_args().root)
