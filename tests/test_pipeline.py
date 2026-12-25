"""Regression tests for nest-local identifiers and the daily SRI denominator."""
import unittest

import pandas as pd

from pipeline.sri_construction import compute_sri, sri_to_edge_list


class DailyRatio(unittest.TestCase):
    def test_multiple_nests_and_solo_days(self):
        rows = []
        for day in range(4):
            if day != 3:
                rows.append(("P", "g", day, "west", 0, "A"))
            if day != 2:
                rows.append(("P", "g", day, "west" if day == 0 else "east", 0, "B"))
            rows.append(("P", "g", day, "north", 0, "C"))
        membership = pd.DataFrame(rows, columns="plot colony date nest_id event_id bird_id".split())
        events = membership.drop(columns="bird_id").drop_duplicates()
        result = compute_sri(events, membership, membership)
        pair = result.set_index(["bird_a", "bird_b"]).loc[("A", "B")]
        self.assertEqual(pair[["X", "YA", "YB", "YAB"]].tolist(), [1, 1, 1, 1])
        self.assertEqual(pair.SRI, .25)
        self.assertEqual(sri_to_edge_list(result).association.tolist(), [.25])
