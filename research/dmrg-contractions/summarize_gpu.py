"""Report screen minima for each device/trace and distinguish dynamic Strassen nodes."""
import argparse
import json
import statistics
from collections import Counter
from pathlib import Path


def varying_nodes(tree):
    depends = []

    def visit(node):
        if isinstance(node, str):
            return node == "theta"
        left = visit(node[0])
        right = visit(node[1])
        depends.append(left or right)
        return depends[-1]

    visit(tree)
    return depends


def summarize(path):
    record = json.loads(path.read_text(encoding="utf-8"))
    times = {}
    counts = Counter()
    errors = []
    for trial in record["trials"]:
        if "method" not in trial:
            counts["excluded_trees"] += 1
            continue
        method = trial["method"]
        if method == "CuPy GEMM":
            label = "classical"
        elif method == "CuPy one rank-seven node":
            dynamic = varying_nodes(trial["tree"])[trial["rank_seven_node"]]
            label = "rank7_dynamic" if dynamic else "rank7_setup"
        elif method == "cuTensorNet optimized network":
            label = "cutensornet"
        else:
            raise ValueError(method)
        counts[label] += 1
        errors.append(trial["max_relative_l2"])
        key = 1000 * trial["amortized_on_device_seconds"]
        if label not in times or key < times[label]["amortized_ms"]:
            times[label] = dict(amortized_ms=key,
                                warm_device_ms=1000 * statistics.median(trial["on_device_seconds"]),
                                host_roundtrip_ms=1000 * statistics.median(trial["host_vector_roundtrip_seconds"]),
                                setup_ms=1000 * trial["setup_seconds"])
    return dict(device=record["device"], trace=record["trace"], counts=dict(counts),
                upload_ms=1000 * record["initial_upload_seconds"],
                maxima_relative_error=max(errors), best_in_screen=times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps([summarize(path) for path in args.files], indent=2, allow_nan=False))
