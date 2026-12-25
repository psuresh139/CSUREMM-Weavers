from unittest import TestCase
from itertools import combinations
from observability import basis, cover, differences, split, errors
from demo import example


class DesignTests(TestCase):
    def test_split_theorem(self):
        for n in range(4, 10):
            e = list(combinations(range(n), 2))
            for k in range(2, n-1):
                r = len(basis(differences(split(range(n), k, e))))
                self.assertEqual(r, len(e)-(n if 2*k == n else 1))

    def test_every_single_omission_on_five(self):
        pairs = list(combinations(range(5), 2))
        for omitted in pairs:
            edges = [e for e in pairs if e != omitted]
            self.assertEqual(len(basis(differences(split(range(5), 2, edges)))), 9)

    def test_no_cross_block_centering(self):
        self.assertFalse(basis(differences([[1]]) + differences([[0]])))

    def test_nonconstant_but_confounded(self):
        rows = differences(split(range(4), 2, [(0, 1), (2, 3)]))
        self.assertEqual(len(basis(rows)), 1)
        self.assertTrue(all(a == b for a, b in rows))

    def test_minimum_cover(self):
        panels, ranks = example()
        self.assertEqual((len(panels), ranks[0], ranks[-1]), (4, 7, 19))
        self.assertEqual(cover([]), ())

    def test_binomial(self):
        self.assertLess(12*max(errors(242, 101)), 0.05)
