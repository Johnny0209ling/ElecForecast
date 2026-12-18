"""Time travel, evaluation coverage and zero/extrema metric contracts."""
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.validation_protocol import assert_history_before, evaluate_forecast, generate_windows, point_metrics, validate_score_population


class ValidationProtocolTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads(Path("configs/validation_protocol.json").read_text(encoding="utf-8"))
        self.index = pd.date_range("2021-01-01", periods=960, freq="15min")

    def test_no_training_label_at_or_after_cutoff(self):
        assert_history_before(self.index[:2], self.index[2])
        with self.assertRaises(ValueError):
            assert_history_before(self.index[:3], self.index[2])
        with self.assertRaises(ValueError):
            assert_history_before([pd.NaT], self.index[2])

    def test_zero_truth_participates_except_in_mape(self):
        m = point_metrics([0, 10, np.nan], [5, 12, 200])
        self.assertEqual(m["valid_points"], 2)
        self.assertEqual(m["MAE"], 3.5)
        self.assertAlmostEqual(m["RMSE"], np.sqrt(14.5))
        self.assertEqual(m["WAPE_pct"], 70)
        self.assertEqual(m["MAPE_pct"], 20)
        self.assertEqual(m["MAPE_participation"], .5)
        z = point_metrics([0, 0], [0, 1])
        self.assertTrue(np.isnan(z["WAPE_pct"]))
        self.assertTrue(np.isnan(z["MAPE_pct"]))

    def test_missing_predictions_not_allowed_even_for_missing_truth(self):
        with self.assertRaises(ValueError):
            point_metrics([1, np.nan], [1, np.nan])
        with self.assertRaises(ValueError):
            point_metrics([1, 2], [1, -1])

    def test_partial_days_excluded_and_tied_extreme_uses_earliest(self):
        actual = pd.Series(10.0, index=self.index)
        predicted = actual.copy()
        actual.iloc[0] = np.nan
        actual.iloc[96:98] = 20
        predicted.iloc[98] = 20
        result, daily = evaluate_forecast(actual, predicted)
        self.assertEqual(result["valid_points"], 959)
        self.assertEqual(result["complete_days"], 9)
        self.assertFalse(daily.iloc[0].complete_actual_day)
        self.assertTrue(np.isnan(daily.iloc[0].max_abs_error_kw))
        self.assertEqual(daily.iloc[1].actual_max_time, "00:00")
        self.assertEqual(daily.iloc[1].max_time_error_min, 30)
        self.assertAlmostEqual(result["peak_time_MAE_min"], 30/9)

    def test_unknown_final_truth_has_no_score(self):
        result, _ = evaluate_forecast(pd.Series(np.nan, index=self.index), pd.Series(10.0, index=self.index))
        self.assertEqual(result["evaluation_status"], "no_actual_labels")
        self.assertEqual(result["valid_points"], 0)
        self.assertTrue(np.isnan(result["RMSE"]))
        with self.assertRaises(ValueError):
            evaluate_forecast(pd.Series(1., index=self.index), pd.Series(1., index=self.index[::-1]))

    def test_window_counts_parent_cutoffs_and_bad_inner_offset(self):
        windows = generate_windows(self.cfg)
        self.assertEqual(windows.role.value_counts().to_dict(), {"inner": 74, "development": 30, "confirmation": 6, "final": 1})
        parents = windows.set_index("window_id")
        for r in windows.loc[windows.role.eq("inner")].itertuples():
            self.assertLess(r.target_end_exclusive, parents.loc[r.parent_window_id, "origin"])
        bad = dict(self.cfg, inner_offsets_days=[5])
        with self.assertRaises(ValueError):
            generate_windows(bad)

    def test_comparisons_reject_omitted_windows_and_different_truth(self):
        scores = pd.DataFrame({"model_id": ["a", "a", "b", "b"], "window_id": ["w1", "w2", "w1", "w2"], "truth_signature": ["s1", "s2", "s1", "s2"]})
        validate_score_population(scores, ["w1", "w2"])
        with self.assertRaises(ValueError):
            validate_score_population(scores.iloc[:3], ["w1", "w2"])
        scores.loc[3, "truth_signature"] = "different-mask-with-same-count"
        with self.assertRaises(ValueError):
            validate_score_population(scores, ["w1", "w2"])


if __name__ == "__main__":
    unittest.main()
