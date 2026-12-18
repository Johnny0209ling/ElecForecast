"""EDA population, date matching and temporal-spacing contracts."""
import unittest

import numpy as np
import pandas as pd

from src.exploratory_analysis import build_daily, lag_correlations, matched_calendar, paired_hours, safe_corr, weather_correlations


class ExploratoryAnalysisTests(unittest.TestCase):
    def history(self, start="2020-01-01", days=3):
        idx = pd.date_range(start, periods=days*96, freq="15min", name="timestamp")
        return pd.DataFrame({"load_kw": 100.0, "has_order_record": False, "tmax_c": 25.0,
                             "tmin_c": 15.0, "weather": "晴", "wind_day": "风", "wind_night": "风"}, index=idx)

    def test_daily_weather_counts_days_and_preserves_zero_truth(self):
        h = self.history()
        h.loc[h.index[0], ["load_kw", "has_order_record"]] = [0, True]
        h.loc[h.index[96], "load_kw"] = np.nan
        h.loc[h.index[192:212], "has_order_record"] = True
        d = build_daily(h)
        self.assertEqual(len(d), 3)
        self.assertEqual(d.observed_points.tolist(), [96, 95, 96])
        self.assertEqual(d.zero_points.tolist(), [1, 0, 0])
        self.assertAlmostEqual(d.iloc[0].observed_mean_kw, 9500/96)
        self.assertEqual(d.iloc[0].nonorder_mean_kw, 100)
        self.assertEqual(d.weather_analysis_eligible.tolist(), [True, False, False])

    def test_hour_pairs_exclude_any_order_or_missing_point(self):
        h = self.history(days=1)
        h.loc[h.index[0], "load_kw"] = 120
        h.loc[h.index[4], "has_order_record"] = True
        h.loc[h.index[8], "load_kw"] = np.nan
        pairs = paired_hours(h)
        self.assertEqual(len(pairs), 22)
        self.assertEqual(pairs.iloc[0].difference_kw, 20)
        self.assertEqual(pairs.iloc[0].boundary_ratio, 1.2)
        self.assertNotIn(pd.Timestamp("2020-01-01 01:00"), pairs.index)
        self.assertNotIn(pd.Timestamp("2020-01-01 02:00"), pairs.index)

    def test_year_matching_intersects_monthdays_and_removes_leapday(self):
        dates = pd.to_datetime(["2019-02-28", "2019-03-01", "2020-02-28", "2020-02-29", "2020-03-01", "2020-09-01"])
        daily = pd.DataFrame({"year": dates.year, "month_day": dates.strftime("%m-%d"),
                              "weather_analysis_eligible": [True, False, True, True, True, True],
                              "nonorder_mean_kw": [10, 10, 20, 20, 20, 20], "observed_mean_kw": 10}, index=dates)
        panel, summary = matched_calendar(daily)
        self.assertEqual(set(panel.month_day), {"02-28"})
        self.assertEqual(summary.matched_days.tolist(), [1, 1])

    def test_lag_does_not_compress_time_after_missing_rows(self):
        h = self.history(days=1).iloc[:6].copy()
        h.load_kw = [1., np.nan, 3., 4., 5., 6.]
        h.loc[h.index[4], "has_order_record"] = True
        result = lag_correlations(h, [1])
        self.assertEqual(int(result.iloc[0].pairs), 3)  # (3,4),(4,5),(5,6), not(1,3).
        self.assertEqual(int(result.iloc[1].pairs), 1)  # Only(3,4)has no event endpoint.
        self.assertTrue(np.isnan(result.iloc[1].pearson))

    def test_weather_difference_never_bridges_ineligible_dates(self):
        h = self.history(days=8)
        for i in range(8):
            h.iloc[i*96:(i+1)*96, h.columns.get_loc("load_kw")] = 100+i*10
            h.iloc[i*96:(i+1)*96, h.columns.get_loc("tmax_c")] = 20+i
        h.loc[h.index[3*96], "load_kw"] = np.nan
        d = build_daily(h)
        corr, _ = weather_correlations(d, minimum_group=1)
        raw = corr.loc[corr.scope.eq("全部合格日") & corr.weather_variable.eq("tmax_c")].iloc[0]
        diff = corr.loc[corr.scope.eq("相邻合格日一阶差分") & corr.weather_variable.eq("tmax_c")].iloc[0]
        self.assertEqual(raw.days, 7)
        self.assertEqual(diff.days, 5)  # 7 transitions minus the two touching the missing day.
        self.assertAlmostEqual(raw.pearson, 1)
        self.assertTrue(np.isnan(diff.pearson))  # Constant differences have undefined correlation.

    def test_constant_correlation_is_undefined_not_zero(self):
        self.assertTrue(np.isnan(safe_corr(pd.Series([1, 1, 1]), pd.Series([1, 2, 3]))))
        self.assertAlmostEqual(safe_corr(pd.Series([1, 2, 3]), pd.Series([30, 20, 10]), rank=True), -1)


if __name__ == "__main__":
    unittest.main()
