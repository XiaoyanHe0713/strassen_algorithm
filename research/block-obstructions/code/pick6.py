"""Write the best input of a search6 round to its own file.  Usage: pick6.py ROUND.json OUT.json"""
import json
import sys
from pathlib import Path

if __name__ == "__main__":
    res = json.loads(Path(sys.argv[1]).read_text())
    best = max(res, key=lambda d: d["exact"])
    Path(sys.argv[2]).write_text(json.dumps({"la": best["la"], "lb": best["lb"]}))
    print("seed", best["seed"], "exact smallest excess", round(best["exact"], 4), "| all chains:", sorted(round(d["exact"], 3) for d in res))
