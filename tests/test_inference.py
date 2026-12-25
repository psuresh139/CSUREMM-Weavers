import unittest

import numpy as np
import pandas as pd
import torch

from inference import mechanisms as mech
from inference.triangles import graph, Net


class ChannelTests(unittest.TestCase):
    def test_cue_and_uptime(self):
        for accuracy, uptime, rank in ((0.8, 0.85, 32), (0.5, 1, 16), (1, 0, 2)):
            k = mech.channel(accuracy, uptime)
            np.testing.assert_allclose(k.sum(axis=0), 1)
            self.assertEqual(np.linalg.matrix_rank(k), rank)
        with self.assertRaises(ValueError):
            mech.channel(-0.1)

    def test_calibrated_recovery(self):
        k = mech.channel(0.8, 0.85)
        _, truth = mech.truth(mech.theta)
        np.testing.assert_allclose(
            mech.fit(k @ truth, k), mech.conditioned(mech.theta), atol=5e-5
        )

    def test_silence_and_outage_equivalence(self):
        _, truth = mech.truth(mech.theta)
        silence = np.zeros_like(truth)
        silence[[0, 4]] = [0.7, 0.3]
        np.testing.assert_allclose(
            mech.channel(0.8, 0.85) @ truth,
            mech.channel(0.8) @ (0.85 * truth + 0.15 * silence),
        )


class GraphTests(unittest.TestCase):
    def test_periods_and_no_triangles(self):
        frame = pd.DataFrame(
            [(0, 0, 1), (0, 1, 2), (1, 0, 2)], columns=["period", "u", "v"]
        )
        index = graph(frame)
        self.assertEqual(index[2].numel(), 0)
        result = Net("triangle", 2)(torch.zeros(3, 2), index)
        self.assertTrue(torch.isfinite(result).all())

    def test_undirected_relabeling(self):
        frame = pd.DataFrame(
            [(0, 0, 1), (0, 1, 2), (0, 0, 2)], columns=["period", "u", "v"]
        )
        x = torch.arange(6).reshape(3, 2).float()
        for mode in ["neighbor", "triangle"]:
            net = Net(mode, 2).eval()
            score = net(x, graph(frame))
            renamed = frame.assign(u=2 - frame.u, v=2 - frame.v)
            torch.testing.assert_close(score, net(x, graph(renamed)))
