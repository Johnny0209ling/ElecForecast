"""Data-contract checks for ingestion, quarantine, and cross-table alignment."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_audit import Audit, SCHEMAS, digest, parse_times, read_records, run


class DataAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.cfg = json.loads(Path("configs/data_audit.json").read_text(encoding="utf-8"))

    def tearDown(self):
        self.temp.cleanup()

    def write_csv(self, path, kind, rows, header=None):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="gb18030", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(header or SCHEMAS[kind])
            writer.writerows(rows)
        return path

    def test_time_variants_and_invalid_time(self):
        actual = parse_times(pd.Series(["2021/9/1 0:00\\t", "2020年02月09日11点半", "2018-02-14 11点", "2020年07月31日19点45分", "bad"]))
        expected = pd.to_datetime(["2021-09-01 00:00", "2020-02-09 11:30", "2018-02-14 11:00", "2020-07-31 19:45", None])
        self.assertTrue(pd.DatetimeIndex(actual).equals(expected))

    def test_schema_drift_fails(self):
        p = self.write_csv(self.root / "bad.csv", "load", [["2021/9/1", "1"]], ["date", "value"])
        with self.assertRaises(ValueError):
            read_records(p, "load", "gb18030")

    def test_conflicting_load_quarantined_not_averaged(self):
        p = self.write_csv(self.root / "load.csv", "load", [["2021/8/31 0:00", "10"], ["2021/8/31 0:00", "20"], ["2021/8/31 0:15", "0"]])
        a = Audit(self.cfg)
        a.ingest("train_load", p)
        table = a.tables["train_load"]
        self.assertTrue(pd.isna(table.iloc[0].load_kw))
        self.assertTrue(table.iloc[0].conflict)
        self.assertEqual(table.iloc[0].source_rows, "2|3")
        self.assertEqual(table.iloc[1].load_kw, 0)
        self.assertEqual(len(a.records["train_load"]), 3)

    def test_invalid_off_grid_and_missing_values_are_distinct(self):
        p = self.write_csv(self.root / "load.csv", "load", [["bad", "4"], ["2021/8/31 0:01", "5"], ["2021/8/31 0:15", ""], ["2021/8/31 0:30", "inf"], ["2021/8/31 0:45", "-1"]])
        a = Audit(self.cfg)
        a.ingest("train_load", p)
        r = a.records["train_load"]
        self.assertEqual(int(r.flag_invalid_time.sum()), 1)
        self.assertEqual(int(r.flag_off_grid.sum()), 1)
        self.assertEqual(int(r.flag_empty_load.sum()), 1)
        self.assertEqual(int(r.flag_invalid_load.sum()), 1)
        self.assertEqual(int(r.flag_negative_load.sum()), 1)
        self.assertEqual(len(a.tables["train_load"]), 3)
        self.assertFalse(np.isinf(a.tables["train_load"].load_kw).any())

    def test_weather_duplicates_and_conflict(self):
        p = self.write_csv(self.root / "weather.csv", "weather", [
            ["2021年8月30日", "晴", "30℃", "20℃", "风", "风"],
            ["2021年8月30日", "晴", "30℃", "20℃", "风", "风"],
            ["2021年8月31日", "晴", "30℃", "20℃", "风", "风"],
            ["2021年8月31日", "雨", "31℃", "20℃", "风", "风"]])
        a = Audit(self.cfg)
        a.ingest("train_weather", p)
        t = a.tables["train_weather"]
        self.assertEqual(len(t), 2)
        self.assertEqual(t.iloc[0].tmax_c, 30)
        self.assertTrue(t.iloc[1].conflict)
        self.assertTrue(pd.isna(t.iloc[1].weather))

    def test_orders_do_not_export_personnel_or_drop_bad_rows(self):
        p = self.root / "orders.txt"
        p.write_text("负责人：敏感姓名，时间：2021年08月31日10点半，开关状态：半开\n无法解析的人员原文\n", encoding="gb18030")
        frame, _ = read_records(p, "orders", "gb18030")
        self.assertEqual(len(frame), 2)
        self.assertTrue(frame.iloc[1].parse_failed)
        self.assertNotIn("敏感姓名", frame.to_csv())
        self.assertNotIn("人员原文", frame.to_csv())

    def test_end_to_end_grids_provenance_and_hashes(self):
        cfg = self.cfg.copy()
        cfg.update(train_start="2021-08-31 00:00:00", train_end="2021-08-31 23:45:00", data_root="raw", output_root="out", cache_root="cache")
        raw = self.root / "raw"
        for part, start, periods in [("train", "2021-08-31", 96), ("test", "2021-09-01", 960)]:
            times = pd.date_range(start, periods=periods, freq="15min")
            rows = [[str(t), "" if part == "test" else str(i)] for i, t in enumerate(times) if part == "test" or i != 2]
            self.write_csv(raw / cfg["files"][part + "_load"], "load", rows)
            days = pd.date_range(start, periods=1 if part == "train" else 11, freq="D")
            w = [[d.strftime("%Y年%m月%d日"), "晴", "30℃", "20℃", "风", "风"] for d in days]
            self.write_csv(raw / cfg["files"][part + "_weather"], "weather", w)
            (raw / cfg["files"][part + "_orders"]).write_text(f"负责人：敏感姓名，时间：{times[1]}，开关状态：半开\n", encoding="gb18030")
        before = {p: digest(p) for p in raw.rglob("*") if p.is_file()}
        (self.root / "configs").mkdir()
        config_path = self.root / "configs" / "audit.json"
        config_path.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
        out = run(config_path)
        manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        self.assertTrue(manifest["source_hashes_unchanged"])
        self.assertTrue(all(digest(p) == sha for p, sha in before.items()))
        self.assertTrue(all(digest(out / p) == sha for p, sha in manifest["outputs_sha256"].items()))
        train = pd.read_csv(out / "standardized/train_aligned.csv")
        test = pd.read_csv(out / "standardized/test_aligned.csv")
        self.assertEqual(len(train), 96)
        self.assertEqual(len(test), 960)
        self.assertEqual(train.load_kw.isna().sum(), 1)
        self.assertTrue(test.load_kw.isna().all())
        self.assertEqual(train.tmax_c.nunique(), 1)
        self.assertEqual(train.state.notna().sum(), 1)  # State must not be forward-filled.
        self.assertEqual(len(pd.read_csv(out / "standardized/test_weather.csv")), 11)
        self.assertEqual(len(pd.read_csv(out / "standardized/forecast_weather.csv")), 10)
        for p in out.rglob("*"):
            if p.suffix in [".csv", ".json", ".md"]:
                self.assertNotIn("敏感姓名", p.read_text(encoding="utf-8-sig"))


if __name__ == "__main__":
    unittest.main()
