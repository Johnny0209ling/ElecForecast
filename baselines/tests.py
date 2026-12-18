"""Origin-boundary and missing-target tests independent of optional model libraries."""
import unittest

import numpy as np
import pandas as pd

from .features import BaselineData, target_index
from .models import MODEL_CATALOG, predict_baseline, sequence_covariates


class BaselineContractTests(unittest.TestCase):
    def setUp(self):
        idx = pd.date_range("2020-01-01", periods=110 * 96, freq="15min", name="timestamp")
        rng = np.random.default_rng(42)
        slot = idx.hour * 4 + idx.minute // 15
        self.frame = pd.DataFrame({"load_kw": 1000 + 100 * np.sin(2*np.pi*slot/96) + rng.normal(0, 5, len(idx)),
                                   "tmax_c": 25., "tmin_c": 15., "weather": "晴", "state": None, "has_order_record": False}, index=idx)
        self.origin = pd.Timestamp("2020-04-01")
        self.training = {"history_days": 40, "origin_stride_days": 10, "warmup_days": 28}

    def test_future_targets_cannot_change_features_or_training_samples(self):
        a = BaselineData(self.frame, self.training)
        changed = self.frame.copy()
        changed.loc[changed.index >= self.origin, "load_kw"] = 999999
        b = BaselineData(changed, self.training)
        pd.testing.assert_frame_equal(a.features(self.origin), b.features(self.origin))
        xa, ya = a.training_data(self.origin)
        xb, yb = b.training_data(self.origin)
        pd.testing.assert_frame_equal(xa, xb)
        pd.testing.assert_series_equal(ya, yb)
        self.assertLess(ya.index.max(), self.origin)

    def test_day8_week_reference_remains_before_origin(self):
        data = BaselineData(self.frame, self.training)
        values = data.week_references(self.origin)[0]
        expected = data.history(self.origin).loc[self.origin - pd.Timedelta(days=7)]
        self.assertEqual(values[0], expected)
        self.assertEqual(values[7*96], expected)

    def test_rule_predictions_ignore_future_truth_and_exogenous_values(self):
        changed = self.frame.copy()
        changed.loc[changed.index >= self.origin, ["load_kw", "tmax_c", "tmin_c"]] = np.nan
        data = BaselineData(changed, self.training)
        for model in ["seasonal_day", "seasonal_week", "multiweek_mean"]:
            a, _ = predict_baseline(model, BaselineData(self.frame, self.training), self.origin)
            b, _ = predict_baseline(model, data, self.origin)
            pd.testing.assert_series_equal(a, b)
            self.assertEqual(len(a), 960)

    def test_missing_target_is_not_imputed_into_training(self):
        missing = pd.Timestamp("2020-03-15 12:00")
        self.frame.loc[missing, "load_kw"] = np.nan
        data = BaselineData(self.frame, self.training)
        X, y = data.training_data(self.origin)
        self.assertNotIn(missing, y.index)
        self.assertTrue(np.isfinite(X.to_numpy()).all())
        self.assertTrue(y.notna().all())

    def test_ridge_is_invariant_to_future_truth_and_produces_valid_forecast(self):
        changed = self.frame.copy()
        changed.loc[changed.index >= self.origin, "load_kw"] = 1e9
        a, meta = predict_baseline("ridge", BaselineData(self.frame, self.training), self.origin, {"alpha": 1})
        b, _ = predict_baseline("ridge", BaselineData(changed, self.training), self.origin, {"alpha": 1})
        pd.testing.assert_series_equal(a, b)
        self.assertTrue(a.index.equals(target_index(self.origin)))
        self.assertTrue(np.isfinite(a).all() and a.ge(0).all())
        self.assertLess(pd.Timestamp(meta["training_end"]), self.origin)

    def test_sequence_covariates_use_consistent_fourier_phase(self):
        data = BaselineData(self.frame, self.training)
        x = sequence_covariates(data, self.frame.index[:96*8])
        self.assertAlmostEqual(x.daily_sin1.iloc[0], x.daily_sin1.iloc[96], places=8)
        self.assertAlmostEqual(x.weekly_cos1.iloc[0], x.weekly_cos1.iloc[96*7], places=8)
        self.assertNotIn("load_kw", x)

    def test_catalog_contains_reference_and_strong_comparators(self):
        self.assertEqual(len(MODEL_CATALOG), 9)
        self.assertIn("lightgbm_fixed", MODEL_CATALOG)
        self.assertIn("sarimax_fourier", MODEL_CATALOG)


if __name__ == "__main__":
    unittest.main()
