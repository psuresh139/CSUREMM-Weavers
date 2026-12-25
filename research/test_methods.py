from itertools import product
from unittest import TestCase
import numpy as np
import pandas as pd
from . import coverage as c, likelihood as l, occupancy as o, schedules as s


class Methods(TestCase):
    def test_pulses(self):
        p = pd.DataFrame(dict(reader=[0, 0], date=[1, 1], minute=[4, 9]))
        query = pd.DataFrame(dict(reader=[0, 0, 1], date=[1, 2, 1]))
        a, b = c.distances(query, [5, 5, 5], p)
        np.testing.assert_equal(a, [1, np.inf, np.inf])
        np.testing.assert_equal(b, [4, np.inf, np.inf])
        self.assertAlmostEqual(c.bridge(np.inf, np.inf, 0.85, 10), 0.85)
        self.assertAlmostEqual(c.bridge(0, 10, 0.85, 10), 1.0)
        np.testing.assert_allclose(c.silence_bounds(0.2, 0.8, 1, 0.5, 1), [0.4, 0.8])

    def test_smoothing_by_enumeration(self):
        k = np.array([1, 1, 0])
        paths = np.array(list(product([0, 1], repeat=3)))
        prob = (
            np.prod(np.where(k == paths, 0.9, 0.1), axis=1)
            * 0.5
            * np.prod(np.where(np.diff(paths) == 0, 0.7, 0.3), axis=1)
        )
        np.testing.assert_allclose(
            c.smooth(k, 1, (0.5, 0.3, 0.7, 0.1, 0.9)), prob @ paths / prob.sum()
        )

    def test_focal_exclusion(self):
        visits = np.zeros((6, 2, 4), int)
        visits[::2, :, :] = [1, 1, 2, 3]

        def score():
            return c.adjust(visits, 1, (0, 1), (0.5, 0.3, 0.7, 0.1, 0.9), [1, 2, 3])

        a = score()
        self.assertLess(a["adjusted"], a["hits"])
        visits[1::2, :, :2] = [2, 3]
        np.testing.assert_allclose(a["posterior"], score()["posterior"])

    def test_exact_multiplicities(self):
        rows = {0: {0, 5}, 1: {5, 10}, 2: {0, 10}, 3: {5, 15}}
        for pinned in [set(), {0}, {1, 2}, {0, 1, 2, 3}]:
            _, obs, T = o.feasible(rows, pinned, 0)
            count = (T[:, :, 0] * T[:, :, 1]).sum(1)
            expected = tuple(np.bincount(count))
            self.assertEqual(o.mass(rows, pinned, 0, 1, set(range(0, 30, 5))), expected)
            self.assertEqual(
                o.statistics(rows, pinned, {(0, 1)}, set(range(0, 30, 5)))[1], expected
            )
            self.assertTrue(o.masks(T, obs, [0, 1])["cue_runs"][(T == obs).all((1, 2))][0])

    def test_likelihood(self):
        blocks = [np.array([[0], [0], [1]]), np.array([[-1], [-1], [0]])]
        model = l.Likelihood(blocks)
        np.testing.assert_allclose(model.information([0]), [[4 / 9]])
        self.assertAlmostEqual(model.fit()[0][0], np.log(2), places=5)
        terms = [([i], x) for i, x in enumerate(blocks)]
        for d in [2, 3]:
            a, b = [(2.0**x) / (2.0**x).mean() for x in blocks]
            target = np.maximum(a, b.T)
            if d > 2:
                target = np.maximum(target, 1)
            self.assertAlmostEqual(l.naming(terms, 2.0, d), target.mean() / d)

    def test_calendar(self):
        np.testing.assert_equal(s.select([4, 3, 2], [0, 1, 2], [5]), [[False, True, True]])
        n = np.array([5, 2, 2, 2])
        seam = np.array([0, 1, 2, 0])
        values = np.array([4, 1, 1, 1.5])
        np.testing.assert_equal(s.solve(n, seam, values, 1, [4]), [[False, True, True, False]])
        b = pd.DataFrame(
            [(i, i // 4, 1, i % 4 // 2, i % 2, 0, i, 1, i % 2) for i in range(8)],
            columns="packet year group day slot scale block cost info".split(),
        )
        _, idx, K = s.plan(b, 1, 2)
        np.testing.assert_equal(K.sum(1), idx.fraction.to_numpy() * 4 // 100)

    def test_placement(self):
        loc = list("ABC")
        distance = pd.DataFrame([[0, 1, 3], [1, 0, 2], [3, 2, 0]], index=loc, columns=loc)
        panel = (np.ones((3, 1)), np.ones(3), [0])
        C, close, scores = s.candidates(loc, distance, 2, panel, panel, 1)
        result = s.choose_sites(C, close, scores, 2.5)
        self.assertTrue(all(C[i].tolist() == [0, 2] for i in result.values()))
