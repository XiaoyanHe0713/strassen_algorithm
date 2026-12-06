"""Collect every nonempty Schur update from a fixed-width pivoted LU."""
import argparse
import csv
import gzip
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parent
SOURCES = json.loads((ROOT / "pipeline-data" / "sources.json").read_text(encoding="utf-8"))
DEFAULT_CACHE = ROOT / "pipeline-data" / "cache"
DEFAULT_OUT = ROOT / "results"
WIDTH = 12
SEED = 20261204


def read_source(name, cache, fetch):
    record = SOURCES[name]
    path = cache / (name + ".mtx.gz")
    if not path.exists() and fetch:
        with urlopen(record["download"], timeout=45) as response:
            compressed = response.read()
        if hashlib.sha256(compressed).hexdigest() != record["sha256_gzip"]:
            raise ValueError(f"downloaded {name} checksum differs")
        cache.mkdir(parents=True, exist_ok=True)
        path.write_bytes(compressed)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Run pipeline.py --fetch to retrieve source matrices.")
    compressed = path.read_bytes()
    if hashlib.sha256(compressed).hexdigest() != record["sha256_gzip"]:
        raise ValueError(f"cached {name} checksum differs")
    lines = iter(gzip.decompress(compressed).decode("ascii").splitlines())
    expected = f"%%MatrixMarket matrix coordinate real {record['symmetry']}"
    if next(lines) != expected:
        raise ValueError("unexpected Matrix Market header")
    data = (line.split() for line in lines if line.strip() and not line.startswith("%"))
    rows, columns, count = map(int, next(data))
    if rows != columns or rows != record["dimension"] or count != record["entries_stored"]:
        raise ValueError("unexpected source dimensions")
    result = np.zeros((rows, columns), dtype=np.float64)
    for i_text, j_text, value_text in data:
        i, j, value = int(i_text)-1, int(j_text)-1, float(value_text)
        result[i, j] += value
        if i != j and record["symmetry"] == "symmetric":
            result[j, i] += value
    return result


def control_shifts(n):
    return 24 * np.arange(n) // (n-1)


def inputs(cache, fetch=False):
    for name in SOURCES:
        yield name, read_source(name, cache, fetch)
    neutral = np.random.Generator(np.random.PCG64(SEED)).uniform(-1., 1., (66, 66))
    yield "neutral", neutral
    yield "graded", np.ldexp(neutral, control_shifts(len(neutral))[None, :])


@dataclass
class Update:
    start: int
    stop: int
    left: np.ndarray
    right: np.ndarray
    trailing: np.ndarray
    permutation: np.ndarray


@dataclass
class Factorization:
    packed: np.ndarray
    permutation: np.ndarray
    pivots: list
    updates: list


def blocked_lu(matrix, width=WIDTH):
    """Row swaps include earlier L columns and the unprocessed trailing columns."""
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or width < 1:
        raise ValueError("positive panel width and square matrix required")
    work = np.array(matrix, dtype=np.float64, order="C", copy=True)
    n = len(work)
    permutation = np.arange(n)
    pivots, updates = [], []
    for start in range(0, n, width):
        stop = min(start + width, n)
        for j in range(start, stop):
            pivot = j + int(np.argmax(np.abs(work[j:, j])))
            if work[pivot, j] == 0:
                raise np.linalg.LinAlgError(f"zero pivot at column {j}")
            pivots.append(pivot)
            if pivot != j:
                work[[j, pivot], :] = work[[pivot, j], :]
                permutation[[j, pivot]] = permutation[[pivot, j]]
            work[j+1:, j] /= work[j, j]
            work[j+1:, j+1:stop] -= np.outer(work[j+1:, j], work[j, j+1:stop])
        if stop == n:
            continue
        # Solve L11 U12 = A12 by unit lower-triangular forward substitution.
        for i in range(start + 1, stop):
            work[i, stop:] -= work[i, start:i] @ work[start:i, stop:]
        update = Update(start, stop, work[stop:, start:stop].copy(),
                        work[start:stop, stop:].copy(), work[stop:, stop:].copy(),
                        permutation.copy())
        updates.append(update)
        work[stop:, stop:] -= update.left @ update.right
    return Factorization(work, permutation, pivots, updates)


def digest(matrix):
    return hashlib.sha256(np.asarray(matrix, dtype="<f8").tobytes(order="C")).hexdigest()


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def log_span(values):
    positive = np.abs(values[values != 0])
    return float(np.log2(positive.max()) - np.log2(positive.min())) if positive.size else 0.


def check_factors(matrix, factor):
    lower = np.tril(factor.packed, -1) + np.eye(len(matrix))
    upper = np.triu(factor.packed)
    residual = np.linalg.norm(matrix[factor.permutation] - lower @ upper, np.inf)
    rel = residual / np.linalg.norm(matrix, np.inf)
    scaled = residual / np.linalg.norm(abs(lower) @ abs(upper), np.inf)
    if not np.isfinite(scaled) or scaled > 10*len(matrix)*np.finfo(float).eps:
        raise ArithmeticError("LU factors do not reproduce P A to working accuracy")
    return float(rel), float(scaled)


def collect(cache, out, fetch=False):
    rows, details = [], {}
    frozen = cache / "frozen"
    frozen.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1, user_api="blas"):
        for name, matrix in inputs(cache, fetch):
            factor = blocked_lu(matrix)
            rel, scaled = check_factors(matrix, factor)
            details[name] = dict(n=len(matrix), nonzeros=int(np.count_nonzero(matrix)),
                                 input_entry_span_bits=log_span(matrix),
                                 input_column_max_span_bits=log_span(np.abs(matrix).max(axis=0)),
                                 input_sha256=digest(matrix), pivot_rows=factor.pivots,
                                 final_permutation=factor.permutation.tolist(),
                                 n_swaps=sum(p != j for j, p in enumerate(factor.pivots)),
                                 norminf_rel_factor_residual=rel,
                                 norminf_scaled_factor_residual=scaled)
            for update in factor.updates:
                x, y = update.left, update.right
                panel_id = f"{name}-{update.start:03d}"
                np.savez_compressed(frozen / (panel_id + ".npz"), left=x, right=y,
                                    trailing=update.trailing, permutation=update.permutation)
                rows.append(dict(matrix=name, panel_id=panel_id, start=update.start, stop=update.stop,
                                 m=x.shape[0], k=x.shape[1], n=y.shape[1],
                                 left_nonzeros=np.count_nonzero(x), right_nonzeros=np.count_nonzero(y),
                                 left_row_max_span_bits=log_span(np.abs(x).max(axis=1)),
                                 right_col_max_span_bits=log_span(np.abs(y).max(axis=0)),
                                 left_sha256=digest(x), right_sha256=digest(y),
                                 trailing_sha256=digest(update.trailing)))
    write_csv(out / "pipeline_panels.csv", rows)
    (out / "pipeline_inputs.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--out", type=Path,
                        help="manifest and metadata destination (default: CACHE/results)")
    args = parser.parse_args()
    collect(args.cache, args.out or args.cache / "results", args.fetch)
