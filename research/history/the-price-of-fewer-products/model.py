"""Exact addition counts and optimal level order for a prescribed kernel multiset.

Shape tuples use (rows, shared dimension, columns). All levels use the same
kernel across the whole level, and classical leaf dot products start with the
first product. Dense padded entries take part in the arithmetic.
"""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import prod
from operator import index

import numpy as np

from schemes import SCHEMES


@dataclass(frozen=True)
class Profile:
    dims: tuple[int, int, int]
    rank: int
    additions: tuple[int, int, int]


@lru_cache(None)
def profile(name):
    """Return partition factors, supplied rank, and block additions (U,V,W)."""
    scheme = SCHEMES[name]
    support_sizes = (
        np.count_nonzero(scheme.U, axis=0),
        np.count_nonzero(scheme.V, axis=0),
        np.count_nonzero(scheme.W, axis=1),
    )
    additions = tuple(int(np.maximum(sizes - 1, 0).sum()) for sizes in support_sizes)
    return Profile(tuple(map(int, scheme.dims)), int(scheme.U.shape[1]), additions)


def _shape(shape):
    dims = tuple(map(index, shape))
    if len(dims) != 3 or min(dims) < 1:
        raise ValueError("shape must specify three positive integer dimensions (m,k,n)")
    return dims


def _padded(shape, counts):
    split = tuple(prod(profile(name).dims[i] ** count for name, count in counts.items())
                  for i in range(3))
    return tuple(((n + d - 1) // d) * d for n, d in zip(_shape(shape), split))


def _next(shape, nodes, scheme):
    m, k, n = (s // d for s, d in zip(shape, scheme.dims))
    linear = tuple(nodes * add * area for add, area in
                   zip(scheme.additions, (m * k, k * n, m * n)))
    return (m, k, n), nodes * scheme.rank, linear


@dataclass(frozen=True)
class Cost:
    padded_shape: tuple[int, int, int]
    leaf_shape: tuple[int, int, int]
    leaf_calls: int
    linear: tuple[int, int, int]
    leaf_multiplies: int
    leaf_additions: int


def word_cost(word, shape):
    """Count the three linear stages, leaf scalar multiplies, and leaf additions."""
    word = tuple(word)
    padded = _padded(shape, Counter(word))
    dims, nodes = padded, 1
    totals = [0, 0, 0]
    for name in word:
        dims, nodes, linear = _next(dims, nodes, profile(name))
        for i, value in enumerate(linear):
            totals[i] += value
    m, k, n = dims
    return Cost(padded, dims, nodes, tuple(totals),
                nodes * m * k * n, nodes * m * (k - 1) * n)


def _weights(weights):
    values = tuple(Fraction(str(w)) for w in weights)
    if len(values) != 3 or min(values) < 0:
        raise ValueError("supply three nonnegative objective weights (U,V,W)")
    return tuple(w.numerator if w.denominator == 1 else w for w in values)


def optimal_rotations(multiset, shape, weights=(1, 1, 1)):
    """Minimize weighted additions for rotations A/B/C by sorting marginal costs.

    Ties use lexicographic order among eligible letters. Zero weights are
    supported. The rule requires the three 16-nonzero coefficient tables.
    """
    counts = {name: index(count) for name, count in Counter(multiset).items()}
    if any(name not in ("A", "B", "C") or count < 0
           for name, count in counts.items()):
        raise ValueError("this ordering rule requires a multiset of A, B and C")
    m, k, n = _padded(shape, counts)
    u, v, w = _weights(weights)
    marginal = dict(A=u*m*k, B=w*m*n, C=v*k*n)
    word = []
    for _ in range(sum(counts.values())):
        name = min((c for c in counts if counts[c]), key=lambda c: (marginal[c], c))
        word.append(name)
        counts[name] -= 1
        marginal[name] *= Fraction(3, 2)
    return "".join(word)


@dataclass(frozen=True)
class Optimum:
    word: str
    value: int | Fraction
    ties: int
    states: int


def optimize_order(multiset, shape, weights=(1, 1, 1), maximize=False):
    """Find an exact weighted optimum. Return the first lexicographic optimum and tie count.

    Supply letters (e.g. "AABBC") or a mapping from codes to nonnegative counts.
    Weights can be integers, Fractions or finite decimal strings. Numeric decimals
    use their string representations. Counts and costs grow with Python integers.
    """
    counts = Counter(multiset)
    for name, count in counts.items():
        profile(name)
        if index(count) < 0:
            raise ValueError("multiplicities must be nonnegative")
    names = tuple(sorted(name for name in counts if counts[name]))
    target = tuple(index(counts[name]) for name in names)
    schemes = tuple(profile(name) for name in names)
    padded = _padded(shape, {name: count for name, count in zip(names, target)})
    weights = _weights(weights)
    first_choice = {}

    @lru_cache(None)
    def solve(used):
        if used == target:
            return 0, 1
        # Every path reaching this state has the same shape and node count.
        nodes = prod(s.rank ** t for s, t in zip(schemes, used))
        dims = tuple(padded[i] // prod(s.dims[i] ** t for s, t in zip(schemes, used))
                     for i in range(3))
        best = None
        ties = 0
        for j, scheme in enumerate(schemes):
            if used[j] == target[j]:
                continue
            child = used[:j] + (used[j] + 1,) + used[j + 1:]
            child_cost, child_ties = solve(child)
            _, _, linear = _next(dims, nodes, scheme)
            value = child_cost + sum(a * w for a, w in zip(linear, weights))
            if best is None or (value > best if maximize else value < best):
                best, ties = value, child_ties
                first_choice[used] = j
            elif value == best:
                ties += child_ties
        return best, ties

    state = (0,) * len(names)
    value, ties = solve(state)
    word = []
    while state != target:
        j = first_choice[state]
        word.append(names[j])
        state = state[:j] + (state[j] + 1,) + state[j + 1:]
    return Optimum("".join(word), value, ties, solve.cache_info().currsize)
