from tempfile import TemporaryDirectory
from unittest import TestCase

from dataset.demo import run


class SourceToGraph(TestCase):
    def test_two_network_methods(self):
        with TemporaryDirectory() as tmp:
            results = run(tmp)
        for method in ("fixed5", "gmm"):
            edges = results[method]
            weights = edges.set_index(["bird_a", "bird_b"])["weight"]
            self.assertEqual(len(weights), 2)
            self.assertAlmostEqual(weights["XX11", "XX22"], 2 / 3)
            self.assertAlmostEqual(weights["XX22", "XX33"], 1 / 3)
