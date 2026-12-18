"""Regression test: standalone prediction CSVs need model IDs before pooling."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from baselines.cpu_experiment import paths_for, summarize
from baselines.cpu_logging import write_json
from src.data_audit import digest, save_csv
from src.validation_protocol import evaluate_forecast


class SummaryRecoveryTest(unittest.TestCase):
    def test_pooling_identifies_model_from_directory_without_csv_model_column(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            group = base / "comparison"
            group.mkdir()
            stamp, window = "timestamp", "development_20200101"
            index = pd.date_range("2020-01-01", periods=960, freq="15min")
            actual = pd.Series(1000 + np.arange(960) % 96, index=index)
            for name, offset in [("lightgbm", 10), ("ridge", 20)]:
                p = paths_for(base, name, stamp, window)
                pred = actual + offset
                score, daily = evaluate_forecast(actual, pred)
                score.update(model_id=name, window_id=window, origin="2020-01-01")
                write_json(p["metrics"], {"score": score})
                save_csv(pd.DataFrame({"timestamp": index, "actual_load_kw": actual.to_numpy(),
                                       "predicted_load_kw": pred.to_numpy()}), p["prediction"])
                save_csv(daily, p["daily"])
                write_json(p["success"], {"artifact_sha256": {p[k].name: digest(p[k]) for k in ["metrics", "prediction", "daily"]}})
            result = summarize(base, group, {"models": {"lightgbm": {}, "ridge": {}}}, stamp,
                               pd.DataFrame({"window_id": [window]}))
            self.assertAlmostEqual(result.loc["lightgbm", "pooled_RMSE"], 10)
            self.assertAlmostEqual(result.loc["ridge", "pooled_RMSE"], 20)
            self.assertTrue((group / f"report_{stamp}.md").exists())


if __name__ == "__main__":
    unittest.main()
