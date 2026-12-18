"""Temporal boundaries and evidence-denominator tests for4.2."""
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.event_diagnostics import build_analysis, classify_points, contiguous_runs, event_distance, order_events


class EventDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads(Path("configs/event_diagnostics.json").read_text(encoding="utf-8"))

    def history(self, n=25):
        index = pd.date_range("2021-01-01", periods=n, freq="15min", name="timestamp")
        return pd.DataFrame({"load_kw": 200.0, "state": pd.Series(None, index=index, dtype="object"),
                             "source_rows": "2", "has_order_record": False, "delta_kw": 0.0,
                             "missing_source": False, "flag_jump": False}, index=index)

    def test_nearest_event_distance_and_empty_events(self):
        index = pd.date_range("2021-01-01", periods=5, freq="15min")
        actual = event_distance(index, index[[1, 3]])
        np.testing.assert_equal(actual, [15, 0, 15, 0, 15])
        self.assertTrue(np.isinf(event_distance(index, pd.DatetimeIndex([]))).all())

    def test_runs_cross_midnight_without_double_counting(self):
        idx = pd.date_range("2021-01-01 23:15", periods=8, freq="15min")
        mask = pd.Series([False, True, True, True, True, False, True, False], index=idx)
        runs = contiguous_runs(mask)
        self.assertEqual(runs.points.tolist(), [4, 1])
        self.assertEqual(runs.iloc[0].end_exclusive, pd.Timestamp("2021-01-02 00:30"))
        self.assertEqual(runs.iloc[0].duration_hours, 1)

    def test_ratio_excludes_neighbor_orders_and_missing_neighbors(self):
        h = self.history()
        t = h.index[12]
        h.loc[t, ["has_order_record", "state", "load_kw"]] = [True, "半开", 100]
        events, profiles = order_events(h, self.cfg)
        self.assertEqual(events.loc[t, "ratio"], .5)
        self.assertTrue(events.loc[t, "profile_eligible"])
        self.assertEqual(len(profiles), 13)
        h.loc[h.index[13], ["has_order_record", "state"]] = [True, "全开"]
        events, _ = order_events(h, self.cfg)
        self.assertFalse(events.loc[t, "ratio_eligible"])
        self.assertEqual(events.loc[t, "exclusion_reason"], "adjacent_order")
        h.loc[h.index[13], ["has_order_record", "state", "load_kw"]] = [False, None, np.nan]
        events, _ = order_events(h, self.cfg)
        self.assertFalse(events.loc[t, "ratio_eligible"])
        self.assertEqual(events.loc[t, "exclusion_reason"], "missing_neighbor")

    def test_recovery_is_not_normalized_neighbor_identity(self):
        h = self.history()
        t = h.index[12]
        h.loc[t, ["has_order_record", "state", "load_kw"]] = [True, "半开", 150]
        h.loc[h.index[13], "load_kw"] = 400
        events, _ = order_events(h, self.cfg)
        self.assertEqual(events.loc[t, "ratio"], .5)  # Mean(200,400)=300.
        self.assertEqual(events.loc[t, "next_previous_ratio"], 2)
        self.assertFalse(events.loc[t, "neighbors_within_recovery_band"])

    def test_jump_matches_both_endpoints_without_point_misclassification(self):
        h = self.history()
        h.loc[h.index[4], ["has_order_record", "state", "load_kw"]] = [True, "全开", 0]
        h.loc[h.index[[4, 5]], "flag_jump"] = True
        jumps = classify_points(h, h.flag_jump, self.cfg, edge=True)
        self.assertEqual(jumps.association.tolist(), ["exact_edge", "exact_edge"])
        points = classify_points(h, h.index.isin(h.index[[5]]), self.cfg)
        self.assertEqual(points.iloc[0].association, "near_15m")

    def test_missing_days_and_target_denominators(self):
        h = self.history(192)
        h.loc[h.index[94:98], "load_kw"] = np.nan
        h.loc[h.index[94:98], "missing_source"] = True
        h.loc[h.index[12], ["has_order_record", "state", "load_kw"]] = [True, "半开", 100]
        orders = h.loc[h.has_order_record, ["state", "source_rows"]]
        result = build_analysis(h, orders, self.cfg)
        self.assertEqual(result["missing_runs"].points.tolist(), [4])
        self.assertEqual(result["daily_quality"].missing.tolist(), [2, 2])
        self.assertEqual(result["monthly_gaps"].missing.sum(), 4)
        self.assertEqual(result["state_summary"].loc["半开", "events"], 1)
        self.assertEqual(result["state_summary"].loc["半开", "ratio_eligible"], 1)
        self.assertEqual(result["consecutive_state_records"].points.tolist(), [1])


if __name__ == "__main__":
    unittest.main()
