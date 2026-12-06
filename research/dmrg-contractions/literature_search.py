"""Search annotated primary sources as hyperedges on methods and applications."""
import argparse
import itertools
import json
from pathlib import Path


def search(sources, targets):
    tagged = {row["id"]: set(row["tags"]) for row in sources}
    direct = [name for name, tags in tagged.items() if targets <= tags]
    for count in range(1, len(tagged) + 1):
        covers = [
            names for names in itertools.combinations(tagged, count)
            if targets <= set.union(*(tagged[name] for name in names))
        ]
        if covers:
            return direct, covers
    return direct, []


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="*", default=["tree search", "rank seven", "environment caching", "time to energy"])
    args = parser.parse_args()
    sources = json.loads(Path(__file__).with_name("literature.json").read_text(encoding="utf-8"))
    direct, covers = search(sources, set(args.tags))
    print("Direct matches in annotated sources:", direct)
    print("Smallest sets of sources covering all requested tags:")
    for names in covers:
        print("  " + ", ".join(names))
