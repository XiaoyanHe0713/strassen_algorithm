import itertools
import random
import unittest
from fractions import Fraction
from math import prod

import numpy as np

from model import optimal_rotations, optimize_order, profile, word_cost
from ordering import exhaustive
from schemes import SCHEMES
from systems import arena_elements


def direct_count(word, shape):
    """Independent oracle: visit each child and each signed linear expression."""
    if not word:
        m, k, n = shape
        return [0, 0, 0, m*k*n, m*n*(k-1)]
    s = SCHEMES[word[0]]
    m, k, n = child_shape = tuple(v // d for v, d in zip(shape, s.dims))
    count = [0]*5
    for j in range(s.rank):
        count[0] += m*k * (sum(int(c != 0) for c in s.U[:,j]) - 1)
        count[1] += k*n * (sum(int(c != 0) for c in s.V[:,j]) - 1)
        child = direct_count(word[1:], child_shape)
        for i in range(5):
            count[i] += child[i]
    for row in s.W:
        count[2] += m*n * (sum(int(c != 0) for c in row) - 1)
    return count


class ArithmeticModelTests(unittest.TestCase):
    def test_direct_schedule(self):
        for word in ["", "S", "K", "L", "AB", "CA", "LS", "BKA"]:
            with self.subTest(word=word):
                shape = (13, 21, 19)
                factors = tuple(prod(SCHEMES[name].dims[i] for name in word) for i in range(3))
                padded = tuple(((s - 1)//f + 1)*f for s, f in zip(shape, factors))
                cost = word_cost(word, shape)
                self.assertEqual(cost.padded_shape, padded)
                self.assertEqual(direct_count(word, padded),
                                 [*cost.linear, cost.leaf_multiplies, cost.leaf_additions])

    def test_classical_decomposition(self):
        cost = word_cost("KKK", (15, 19, 7))
        m, k, n = cost.padded_shape
        self.assertEqual(cost.leaf_multiplies, m*k*n)
        self.assertEqual(sum(cost.linear) + cost.leaf_additions, m*n*(k-1))

    def test_concrete_order_witness(self):
        self.assertEqual(word_cost("SK", (4,)*3).linear, (20, 20, 60))
        self.assertEqual(word_cost("KS", (4,)*3).linear, (40, 40, 80))
        for name in "ABC":
            s = SCHEMES[name]
            self.assertEqual(tuple((f != 0).sum().item() for f in (s.U,s.V,s.W)), (16,)*3)
        for perm in itertools.permutations("ABC"):
            cost = word_cost(perm, (12,)*3)
            self.assertEqual(cost.leaf_calls, 1331)
            self.assertEqual(sum(cost.linear), 4302)

    def test_empty_and_all_ties(self):
        best = optimize_order("", (1,2,3))
        self.assertEqual((best.word, best.value, best.ties, best.states), ("",0,1,1))
        best = optimize_order({"A": 2, "C": 2, "B": 0}, (24,18,16), (0,0,0))
        self.assertEqual((best.word, best.value, best.ties, best.states), ("AACC",0,6,9))
        self.assertEqual(optimal_rotations("CAAC", (24,18,16), (0,0,0)), best.word)

    def test_dp_vs_all_mixed_orders(self):
        shape = (31, 49, 26)
        for letters in ("ASLK", "AABBC", "LSABC"):
            for weights in ((1,1,1), (0,Fraction(5,3),2)):
                results = exhaustive(letters, shape, weights)
                for maximize in (False, True):
                    best = optimize_order(letters, shape, weights, maximize)
                    key = "high" if maximize else "low"
                    self.assertEqual(best.value, results[key])
                    self.assertEqual(best.ties, results[key + "_count"])
                    signature = word_cost(best.word, shape).linear
                    self.assertEqual(best.value, sum(q*c for q,c in zip(weights,signature)))

    def test_rotation_greedy_matches_lattice(self):
        rng = random.Random(103)
        for _ in range(70):
            counts = {name: rng.randint(0,4) for name in "ABC"}
            shape = tuple(rng.randint(1,200) for _ in range(3))
            weights = tuple(Fraction(rng.randrange(7), 3) for _ in range(3))
            self.assertEqual(optimal_rotations(counts, shape, weights),
                             optimize_order(counts, shape, weights).word)

    def test_numpy_integer_dimensions_and_multiplicities(self):
        counts = {"A": 6, "B": 10, "C": 10}
        numpy_counts = {name: np.int64(count) for name, count in counts.items()}
        shape = (12, 12, 12)
        numpy_shape = np.array(shape, dtype=np.int64)
        expected = "BCBCBCBCABCABCABCABCABCABC"
        self.assertEqual(optimal_rotations(counts, shape), expected)
        with np.errstate(over="raise"):
            self.assertEqual(optimal_rotations(numpy_counts, numpy_shape), expected)
            self.assertEqual(optimize_order(numpy_counts, numpy_shape).word, expected)
            self.assertEqual(word_cost(expected, numpy_shape), word_cost(expected, shape))
            wide = (2**33,)*3
            check = exhaustive({"A": np.int64(2), "B": np.int64(1)},
                               np.array(wide), np.array([1,2,3], dtype=np.int64))
            self.assertEqual(check, exhaustive("AAB", wide, (1,2,3)))
            self.assertEqual(check["visited"], 3)
            self.assertEqual(arena_elements(np.array([2**34]*3), "S"), 3*2**66)

    def test_closed_form_extrema(self):
        for h in (1,2,3,4):
            n = 12**h
            best = optimize_order("ABC"*h, (n,)*3)
            worst = optimize_order("ABC"*h, (n,)*3, maximize=True)
            self.assertEqual((best.word,best.ties), ("ABC"*h,6**h))
            self.assertEqual((worst.word,worst.ties), ("A"*h+"B"*h+"C"*h,6))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            optimize_order({"K":-1}, (3,4,5))
        with self.assertRaises(ValueError):
            optimize_order("K", (3,4,5), (1,2))
        with self.assertRaises(ValueError):
            optimal_rotations("SK", (3,4,5))
        with self.assertRaises(ValueError):
            word_cost("S", (1,0,1))
        with self.assertRaises(KeyError):
            profile("unknown")


if __name__ == "__main__":
    unittest.main()
