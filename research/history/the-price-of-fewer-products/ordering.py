"""Reproduce exact ordering experiments (no measured timings or dense allocation)."""

import argparse
import csv
import json
from collections import Counter
from itertools import permutations
from math import factorial, prod
from operator import index
from pathlib import Path

from model import _weights, optimal_rotations, optimize_order, profile, word_cost


def distinct_words(multiset):
    """Enumerate every distinct permutation once without storing prior words."""
    counts = {name: index(count) for name, count in Counter(multiset).items()}
    if any(count < 0 for count in counts.values()):
        raise ValueError("multiplicities must be nonnegative")
    length = sum(counts.values())
    letters = sorted(counts)
    prefix = []

    def visit():
        if len(prefix) == length:
            yield "".join(prefix)
            return
        for name in letters:
            if counts[name]:
                counts[name] -= 1
                prefix.append(name)
                yield from visit()
                prefix.pop()
                counts[name] += 1

    yield from visit()


def exhaustive(multiset, shape, weights):
    weights = _weights(weights)
    low = high = None
    low_count = high_count = visited = 0
    for word in distinct_words(multiset):
        result = word_cost(word, shape)
        value = sum(x*w for x, w in zip(result.linear, weights))
        visited += 1
        if low is None or value < low:
            low, low_count = value, 1
        elif value == low:
            low_count += 1
        if high is None or value > high:
            high, high_count = value, 1
        elif value == high:
            high_count += 1
    return dict(low=low, low_count=low_count, high=high, high_count=high_count,
                visited=visited)


def _csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def packed(triple):
    return "x".join(map(str, triple))


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    cases = [("square_abc_h" + str(h), "ABC" * h, (12**h,)*3, (1, 1, 1), h <= 3)
             for h in (1, 2, 3, 4, 8)]
    cases.extend([
        ("tall", "ABC", (48, 12, 12), (1, 1, 1), True),
        ("long_inner", "ABC", (12, 48, 12), (1, 1, 1), True),
        ("wide", "ABC", (12, 12, 48), (1, 1, 1), True),
        ("output_weighted", "ABCABC", (144,)*3, (1, 1, 3), True),
        ("unequal_padded", "AAABBC", (89, 53, 127), (2, 1, 3), True),
        ("all_kernels", "AABCLSK", (864, 864, 864), (1, 1, 1), True),
        ("all_kernels_weighted", "AABCLSK", (337, 289, 433), (1, 2, 5), True),
    ])
    extrema = []
    checks = {}
    for case, word, shape, weights, enumerate_all in cases:
        best = optimize_order(word, shape, weights)
        worst = optimize_order(word, shape, weights, maximize=True)
        count = factorial(len(word)) // prod(factorial(k) for k in Counter(word).values())
        cost = word_cost(best.word, shape)
        extrema.append(dict(case=case, multiset="".join(sorted(word)), shape=packed(shape),
                            padded=packed(cost.padded_shape), weights=packed(weights),
                            words=count, states=best.states, min_word=best.word,
                            min_cost=best.value, min_ties=best.ties, max_word=worst.word,
                            max_cost=worst.value, max_ties=worst.ties,
                            leaf_calls=cost.leaf_calls, leaf_shape=packed(cost.leaf_shape),
                            leaf_multiplies=cost.leaf_multiplies, leaf_additions=cost.leaf_additions))
        if set(word) <= set("ABC"):
            greedy = optimal_rotations(word, shape, weights)
            assert best.word == greedy, case
        if enumerate_all:
            check = exhaustive(word, shape, weights)
            expected = dict(low=best.value, low_count=best.ties, high=worst.value,
                            high_count=worst.ties, visited=count)
            assert check == expected, case
            checks[case] = check
    _csv(out / "ordering_extrema.csv", extrema)

    by_order = []
    for shape in ((12,12,12), (48,12,12), (12,48,12), (12,12,48)):
        for perm in permutations("ABC"):
            word = "".join(perm)
            cost = word_cost(word, shape)
            u, v, w = cost.linear
            by_order.append(dict(shape=packed(shape), word=word, U=u, V=v, W=w,
                                 total=u+v+w, leaf_multiplies=cost.leaf_multiplies,
                                 leaf_additions=cost.leaf_additions))
    _csv(out / "ordering_components.csv", by_order)
    with (out / "ordering_checks.json").open("w", encoding="utf-8") as output:
        json.dump(dict(exhaustive_checks=checks, kernel_profiles={
            name: vars(profile(name)) for name in "SABCLK"
        }), output, indent=2)
        output.write("\n")
    print(f"{len(extrema)} cases, {sum(x['visited'] for x in checks.values())} "
          "distinct words exhaustively checked across enumerated cases")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    run(parser.parse_args().out)
