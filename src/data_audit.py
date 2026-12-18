"""Read-only ingestion and quality audit. Run: python -m src.data_audit."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

SCHEMAS = {
    "load": ["数据时间", "总有功功率（kw）"],
    "weather": ["日期", "天气状况", "最高温度", "最低温度", "白天风力风向", "夜晚风力风向"],
}
FIELDS = {
    "load": ["load_kw"],
    "weather": ["weather", "tmax_c", "tmin_c", "wind_day", "wind_night"],
    "orders": ["state"],
}
ISSUE_FIELDS = ["dataset", "source_file", "source_row", "timestamp", "rule", "severity", "detail"]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean_text(value: str) -> str:
    return str(value).replace("\\t", "").replace("\t", "").strip()


def parse_times(values: pd.Series) -> pd.Series:
    def normalize(value):
        text = clean_text(value).replace("年", "-").replace("月", "-").replace("日", " ")
        text = text.replace("点半", ":30").replace("点", ":").replace("分", "")
        if text.endswith(":"):
            text += "00"
        return text
    return pd.to_datetime(values.map(normalize), format="mixed", errors="coerce")


def read_records(path: Path, kind: str, encoding: str) -> tuple[pd.DataFrame, int]:
    """Keep line provenance; never export whole order lines containing personnel data."""
    if kind == "orders":
        rows = []
        for line_no, line in enumerate(path.read_text(encoding=encoding).splitlines(), 1):
            if not line.strip():
                continue
            match = re.search(r"时间[：:]?\s*(.*?)，.*?状态[：:]\s*([^，,\s]+)", line)
            rows.append({"source_row": line_no, "raw_timestamp": match[1] if match else "",
                         "state": match[2] if match else "", "parse_failed": match is None})
        if not rows:
            raise ValueError(f"工单文件为空: {path.name}")
        frame = pd.DataFrame(rows)
        frame["timestamp"] = parse_times(frame.raw_timestamp)
        frame["state"] = frame.state.map(clean_text)
        return frame, 0

    rows = []
    with path.open(encoding=encoding, newline="") as handle:
        reader = csv.reader(handle)
        original_header = next(reader)
        header = [clean_text(x) for x in original_header]
        if header != SCHEMAS[kind]:
            raise ValueError(f"{path.name} 字段不符合预期: {header}")
        changed = sum(a != b for a, b in zip(original_header, header))
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f"{path.name} 第{reader.line_num}行列数错误")
            rows.append({**dict(zip(header, row)), "source_row": reader.line_num})
    if not rows:
        raise ValueError(f"CSV文件为空: {path.name}")
    frame = pd.DataFrame(rows)
    time_column = "数据时间" if kind == "load" else "日期"
    frame["raw_timestamp"] = frame[time_column]
    frame["timestamp"] = parse_times(frame.raw_timestamp)
    if kind == "load":
        frame["raw_load"] = frame[SCHEMAS[kind][1]]
        frame["load_kw"] = pd.to_numeric(frame.raw_load.map(clean_text), errors="coerce")
        keep = ["source_row", "raw_timestamp", "timestamp", "raw_load", "load_kw"]
    else:
        for raw, normalized in zip(SCHEMAS[kind][1:], FIELDS[kind]):
            frame["raw_" + normalized] = frame[raw]
            if normalized in ["tmax_c", "tmin_c"]:
                # Reject unrecognized suffixes rather than silently extracting a number.
                value = frame[raw].map(clean_text).str.extract(r"^(-?\d+(?:\.\d+)?)\s*(?:℃|°C|度)?$", expand=False)
                frame[normalized] = pd.to_numeric(value, errors="coerce")
            else:
                frame[normalized] = frame[raw].map(clean_text).replace("", pd.NA)
        keep = ["source_row", "raw_timestamp", "timestamp"] + FIELDS[kind] + ["raw_" + f for f in FIELDS[kind]]
    return frame[keep].copy(), changed


class Audit:
    def __init__(self, config: dict):
        self.config = config
        self.issues = []
        self.checks = []
        self.logs = []
        self.profiles = []
        self.column_profiles = []
        self.records = {}
        self.tables = {}

    def check(self, dataset, rule, affected, denominator, severity, detail):
        self.checks.append({"dataset": dataset, "rule": rule, "affected": int(affected),
                            "denominator": int(denominator),
                            "rate": float(affected / denominator) if denominator else None,
                            "severity": severity, "detail": detail})

    def mark(self, name, frame, mask, rule, severity, detail):
        mask = pd.Series(mask, index=frame.index).fillna(False).astype(bool)
        frame["flag_" + rule] = mask
        self.check(name, rule, mask.sum(), len(frame), severity, detail)
        for row in frame.loc[mask].itertuples():
            self.issues.append({"dataset": name, "source_file": self.config["files"][name],
                                "source_row": row.source_row, "timestamp": row.timestamp,
                                "rule": rule, "severity": severity, "detail": detail})

    def ingest(self, name, path):
        kind = name.split("_", 1)[1]
        frame, changed = read_records(path, kind, self.config["encoding"])
        n = len(frame)
        self.logs.append({"dataset": name, "action": "normalize_header", "affected": changed,
                          "policy": "移除实际制表符、字面量\\t与首尾空白；校验明确字段列表"})
        self.logs.append({"dataset": name, "action": "parse_timestamp", "affected": int(frame.timestamp.notna().sum()),
                          "policy": "解析来源时间为本地无时区datetime，兼容中文年月日和点半；保留raw_timestamp，不转换时区"})
        self.mark(name, frame, frame.timestamp.isna(), "invalid_time", "high", "时间无法解析，隔离并保留来源行号")
        altered = frame.raw_timestamp.ne(frame.raw_timestamp.map(clean_text))
        self.mark(name, frame, altered, "time_text_normalized", "info", "清除时间文本中的制表符、字面量\\t或首尾空白")
        off_grid = frame.timestamp.notna() & (frame.timestamp.dt.second.ne(0) | frame.timestamp.dt.microsecond.ne(0))
        if kind == "weather":
            off_grid |= frame.timestamp.notna() & frame.timestamp.ne(frame.timestamp.dt.normalize())
        else:
            off_grid |= frame.timestamp.notna() & frame.timestamp.dt.minute.mod(self.config["frequency_minutes"]).ne(0)
        self.mark(name, frame, off_grid, "off_grid", "high", "时间不在约定日粒度或15分钟网格上，不舍入，不静默丢弃")
        self.mark(name, frame, frame.timestamp.diff().lt(pd.Timedelta(0)), "out_of_order", "low", "输入时间逆序；标准化表显式排序")
        duplicate = frame.timestamp.notna() & frame.timestamp.duplicated(keep=False)
        self.mark(name, frame, duplicate, "duplicate_time", "medium", "同一时间多条记录；后续区分内容相同与冲突")
        frame["usable"] = ~(frame.flag_invalid_time | frame.flag_off_grid)
        if kind == "load":
            empty = frame.raw_load.map(clean_text).eq("")
            self.mark(name, frame, empty, "empty_load", "expected" if name == "test_load" else "high", "测试空标签为预期；历史空值不填补")
            self.mark(name, frame, ~empty & ~np.isfinite(frame.load_kw), "invalid_load", "high", "非空负荷无法解析为有限数值；规范表置空")
            self.mark(name, frame, frame.load_kw.lt(0), "negative_load", "high", "负负荷保留数值并标记，后续决定建模处理")
            self.mark(name, frame, frame.load_kw.eq(0), "zero_load", "review", "零值保留；4.2核实业务原因，不自动判错")
            frame.loc[frame.flag_invalid_load, "load_kw"] = np.nan
        elif kind == "weather":
            missing = frame[FIELDS[kind]].isna().any(axis=1)
            self.mark(name, frame, missing, "missing_weather_field", "high", "温度解析失败或天气字段缺失；不插值")
            self.mark(name, frame, frame.tmax_c.lt(frame.tmin_c), "temperature_inversion", "high", "最高温低于最低温，保留记录待核查")
        else:
            self.mark(name, frame, frame.parse_failed, "invalid_order_record", "high", "无法提取时间或状态；不输出工单原文")
            self.mark(name, frame, ~frame.state.isin(self.config["known_order_states"]), "unknown_state", "review", "不在已观测状态集合中；不推断业务含义")
        fields = FIELDS[kind]
        valid = frame.loc[frame.usable]
        exact_extra = valid.duplicated(["timestamp"] + fields, keep="first")
        self.check(name, "identical_duplicate_excess", exact_extra.sum(), len(frame), "low", "相同时间和内容的冗余行数量；合并仅作用于规范表")
        conflicts = valid.groupby("timestamp")[fields].nunique(dropna=False).max(axis=1).gt(1)
        conflict_times = conflicts.index[conflicts]
        self.mark(name, frame, frame.timestamp.isin(conflict_times), "conflicting_time", "high", "同一时间字段冲突；规范表字段置空，原记录全部保留")
        canonical = valid.drop_duplicates("timestamp", keep="first").set_index("timestamp")[fields].sort_index()
        canonical["source_rows"] = valid.groupby("timestamp").source_row.agg(lambda s: "|".join(map(str, s)))
        canonical["conflict"] = canonical.index.isin(conflict_times)
        canonical.loc[canonical.conflict, fields] = None
        self.logs.append({"dataset": name, "action": "canonicalize", "affected": len(valid) - len(canonical),
                          "policy": "相同时间相同内容合并并保留全部行号；冲突内容不取平均、不任选；非法时间隔离"})
        self.records[name] = frame
        self.tables[name] = canonical
        for column in ["timestamp"] + fields:
            values = frame[column]
            summary = {"dataset": name, "column": column, "dtype": str(values.dtype),
                       "rows": n, "nulls": int(values.isna().sum()), "null_rate": float(values.isna().mean()),
                       "distinct_nonnull": int(values.nunique()), "min": None, "median": None, "max": None}
            if values.notna().any() and (pd.api.types.is_numeric_dtype(values) or pd.api.types.is_datetime64_any_dtype(values)):
                summary.update(min=values.min(), median=values.median(), max=values.max())
            self.column_profiles.append(summary)
        self.profiles.append({"dataset": name, "input_rows": n, "columns": len(fields),
                              "valid_grid_rows": len(valid), "unique_times": len(canonical),
                              "conflict_keys": len(conflict_times), "start": canonical.index.min(), "end": canonical.index.max()})

    def grid(self, name, start, end):
        table = self.tables[name]
        idx = pd.date_range(start, end, freq=f'{self.config["frequency_minutes"]}min')
        grid = table.reindex(idx)
        grid.index.name = "timestamp"
        grid["missing_source"] = ~grid.index.isin(table.index)
        grid["conflict"] = grid.conflict.eq(True)
        self.check(name, "missing_time", grid.missing_source.sum(), len(grid), "high", "完整网格缺少原始记录，不填补负荷")
        outside = table.loc[~table.index.isin(idx)]
        self.check(name, "outside_expected_range", len(outside), len(table), "high", "超出配置时间范围，仍保留在来源记录中")
        for timestamp in grid.index[grid.missing_source]:
            self.issues.append({"dataset": name, "source_file": self.config["files"][name], "source_row": None,
                                "timestamp": timestamp, "rule": "missing_time", "severity": "high", "detail": "期望网格存在，原文件无记录"})
        for timestamp in outside.index:
            self.issues.append({"dataset": name, "source_file": self.config["files"][name], "source_row": outside.loc[timestamp, "source_rows"],
                                "timestamp": timestamp, "rule": "outside_expected_range", "severity": "high", "detail": "超出配置时间范围，来源记录保留"})
        grid["missing_load"] = grid.load_kw.isna()
        self.logs.append({"dataset": name, "action": "complete_time_grid", "affected": int(grid.missing_source.sum()),
                          "policy": "仅补时间轴，新增位置负荷保持空值；超范围原记录保留在records表"})
        self.tables[name] = grid

    def finish_checks(self):
        cfg = self.config
        start = pd.Timestamp(cfg["forecast_start"])
        forecast_end = start + pd.Timedelta(days=cfg["forecast_days"]) - pd.Timedelta(minutes=cfg["frequency_minutes"])
        self.grid("train_load", cfg["train_start"], cfg["train_end"])
        self.grid("test_load", start, forecast_end)
        for name in ["train_weather", "test_weather"]:
            weather = self.tables[name]
            if weather.empty:
                raise ValueError(f"{name} 无有效天气日期")
            days = pd.date_range(weather.index.min(), weather.index.max(), freq="D")
            missing = days.difference(weather.index)
            self.check(name, "missing_date_in_span", len(missing), len(days), "high", "天气首末日期内的缺日数")
            for day in missing:
                self.issues.append({"dataset": name, "source_file": cfg["files"][name], "source_row": None,
                                    "timestamp": day, "rule": "missing_date_in_span", "severity": "high", "detail": "天气首末日期内缺日"})
        self.aligned = {}
        for part in ["train", "test"]:
            load = self.tables[part + "_load"]
            weather = self.tables[part + "_weather"]
            orders = self.tables[part + "_orders"]
            aligned = load.copy()
            # Reindex and assign by position: daily weather repeated without a many-to-many join.
            w = weather.reindex(load.index.normalize())
            aligned["missing_weather_date"] = ~load.index.normalize().isin(weather.index)
            for column in FIELDS["weather"]:
                aligned[column] = w[column].to_numpy()
            aligned["weather_conflict"] = w.conflict.eq(True).to_numpy(dtype=bool)
            aligned["state"] = orders.state.reindex(load.index)
            aligned["order_conflict"] = orders.conflict.reindex(load.index).eq(True)
            aligned["has_order_record"] = load.index.isin(orders.index)
            self.check(part, "weather_unavailable_points", aligned[["tmax_c", "tmin_c", "weather"]].isna().any(axis=1).sum(), len(load), "high", "负荷网格所需天气缺失、冲突或无法解析")
            extra = orders.index.difference(load.index)
            self.check(part, "orders_outside_load_grid", len(extra), len(orders), "medium", "未匹配负荷网格的有效工单时间")
            for timestamp in extra:
                self.issues.append({"dataset": part + "_orders", "source_file": cfg["files"][part + "_orders"],
                                    "source_row": orders.loc[timestamp, "source_rows"], "timestamp": timestamp,
                                    "rule": "orders_outside_load_grid", "severity": "medium", "detail": "无法匹配负荷时间网格"})
            missing_weather = aligned[["tmax_c", "tmin_c", "weather"]].isna().any(axis=1)
            for timestamp in aligned.index[missing_weather]:
                self.issues.append({"dataset": part + "_weather", "source_file": cfg["files"][part + "_weather"],
                                    "source_row": None, "timestamp": timestamp, "rule": "weather_unavailable_points",
                                    "severity": "high", "detail": "该负荷时刻所需天气不可用"})
            self.aligned[part] = aligned
        history = self.aligned["train"]
        delta = history.load_kw.diff()
        absolute = delta.abs()
        median = absolute.median() if absolute.notna().any() else 0.0
        mad = (absolute - median).abs().median() if absolute.notna().any() else 0.0
        self.jump_threshold = max(float(cfg["jump_absolute_floor_kw"]), float(median + cfg["jump_mad_multiplier"] * 1.4826 * mad))
        history["delta_kw"] = delta
        history["flag_jump"] = absolute.gt(self.jump_threshold)
        self.check("train_load", "large_adjacent_change", history.flag_jump.sum(), delta.notna().sum(), "review", f"仅标记相邻有效点负荷差绝对值>{self.jump_threshold:.2f}kW；全样本诊断阈值，非预测特征")
        for timestamp in history.index[history.flag_jump]:
            self.issues.append({"dataset": "train_load", "source_file": cfg["files"]["train_load"],
                                "source_row": history.loc[timestamp, "source_rows"], "timestamp": timestamp,
                                "rule": "large_adjacent_change", "severity": "review", "detail": f"相邻负荷变化{delta.loc[timestamp]:.4f}kW；仅标记，不修正"})
        template = self.records["test_load"]
        expected = pd.date_range(start, forecast_end, freq=f'{cfg["frequency_minutes"]}min')
        exact = len(template) == len(expected) and pd.DatetimeIndex(template.timestamp).equals(expected)
        self.check("test_load", "template_sequence_mismatch", int(not exact), 1, "high", "原始模板解析后顺序必须与预测网格逐点一致")
        self.check("test_load", "unexpected_observed_labels", template.load_kw.notna().sum(), len(template), "review", "本项目测试模板预期无真实负荷；不用于训练")
        test_weather = self.tables["test_weather"]
        self.tables["forecast_weather"] = test_weather.reindex(pd.date_range(start.normalize(), forecast_end.normalize(), freq="D"))
        self.tables["forecast_weather"].index.name = "timestamp"
        self.check("test_weather", "dates_outside_forecast", (~test_weather.index.isin(self.tables["forecast_weather"].index)).sum(), len(test_weather), "info", "保留完整天气表，本次预测视图只使用目标十天")
        self.monthly = history.assign(month=history.index.strftime("%Y-%m")).groupby("month").agg(
            expected_points=("load_kw", "size"), observed_load_points=("load_kw", "count"),
            missing_points=("missing_load", "sum"), zero_points=("load_kw", lambda s: s.eq(0).sum()),
            jump_points=("flag_jump", "sum"), median_load_kw=("load_kw", "median"), mean_load_kw=("load_kw", "mean"))
        self.monthly["missing_rate"] = self.monthly.missing_points / self.monthly.expected_points
        self.monthly["zero_rate"] = self.monthly.zero_points / self.monthly.expected_points


def save_csv(frame, path, index=False):
    frame.to_csv(path, index=index, encoding="utf-8-sig", date_format="%Y-%m-%d %H:%M:%S")


def dictionary_text():
    return """# 数据字典与标准化规则

所有时间按题设本地时间解释，配置假设为 Asia/Shanghai；来源未提供时区，不作时区转换。输出为无时区时间。负荷单位 kW，天气温度为 ℃。

| 来源字段 | 标准字段 | 类型/粒度 | 转换与用途 |
|---|---|---|---|
| 负荷：数据时间 | timestamp | datetime，15分钟 | 清除实际及字面量制表符，解析后排序，不舍入 |
| 总有功功率（kw） | load_kw | float，kW | 空值保留；非法非空数值置空并标记；零值和负值保留 |
| 天气：日期 | timestamp | datetime，日 | 中文日期转日期；对齐时按本地自然日重复到96槽 |
| 天气状况 | weather | string，日 | 清除首尾空白，保留原类别，不编码 |
| 最高温度/最低温度 | tmax_c/tmin_c | float，℃，日 | 校验温度文本后移除单位，不插值 |
| 白天/夜晚风力风向 | wind_day/wind_night | string，日 | 保留原文本，后续再决定特征提取 |
| 工单时间 | timestamp | datetime，事件 | 兼容中文日期、点、点半等；不自动延续状态 |
| 开关状态 | state | string，事件 | 保留状态文字；含义待4.2核实；空值不代表正常运行 |
| 来源文件行 | source_row/source_rows | int/string | 单行行号/同时间所有行号，以竖线分隔；CSV含表头，工单按文本行号 |
| 原时间文本 | raw_timestamp | string | 保留解析前时间；工单仅保留提取的时间，不导出原文及人员信息 |
| 原负荷/天气字段 | raw_load/raw_* | string | 用于核对数值转换；不覆盖原文件 |
| 网格缺记录 | missing_source | bool，15分钟 | 完整网格中没有合法原始时刻；补出的行不填充负荷 |
| 网格缺负荷 | missing_load | bool，15分钟 | 无记录、空值、非法数值或冲突使规范负荷为空 |
| 时间冲突 | conflict | bool | 同时间字段不一致；规范字段置空，来源记录保留全部值 |
| 记录可映射 | usable | bool，原始行 | 仅表示时间可解析且在网格上，不表示数值已通过全部质量检查 |
| 单行质量标记 | flag_* | bool，原始行 | 对应 quality_checks.csv 的 rule，详见问题明细 |
| 大幅相邻变化 | flag_jump/delta_kw | bool/float | 相邻完整网格点差值；只标记；阈值用全历史MAD作离线诊断，不能直接作训练规则 |
| 工单存在 | has_order_record | bool，15分钟 | 该准确时点是否有工单记录，不前向填充 |
| 天气缺日/冲突 | missing_weather_date/weather_conflict | bool | 区分缺日期和存在但字段冲突；必要气象可用性另有检查 |
| 工单冲突 | order_conflict | bool | 同一时点存在冲突状态，state置空 |

## 输出表及关联

- records/：每个输入一张来源记录表，保留行号、原始字段及质量标记；非法时间与非网格记录也保留。
- standardized/train_load.csv、test_load.csv：按配置补全网格，不填补目标值。
- standardized/train_weather.csv、test_weather.csv：完整日天气；相同日期相同内容合并，冲突字段隔离。
- standardized/train_orders.csv、test_orders.csv：准确事件时点状态；不延续到下一事件。
- standardized/forecast_weather.csv：仅本次目标日期天气，完整测试天气另表保留。
- standardized/train_aligned.csv、test_aligned.csv：一行一个15分钟时刻；天气按自然日映射；工单按准确时点映射，保持行数与负荷网格一致。
- quality_checks.csv：规则影响数量、分母与比例；不同规则可重叠，不能相加作为总问题数。
- column_profiles.csv：标准字段类型、非空类别数、缺失比例及适用的数值/时间最小值、中位数、最大值。
- issues.csv：来源行与具体问题；缺时间点等新增网格问题无原始行号。
- monthly_quality.csv：历史按月的网格数、有效负荷数、缺失、零值、突变与负荷水平；比率以月网格点数为分母。
- manifest.json：输入指纹、配置、脚本指纹、运行环境、阈值和输出校验和。

本阶段不推断异常成因、不填补目标、不训练模型、不选择验证窗口。天气被视为题设已知输入，其实际发布时间与工单发布时间未提供。
"""


def write_report(audit: Audit, out: Path):
    h = audit.tables["train_load"]
    t = audit.tables["test_load"]
    rows = ["# 4.1 数据接入与质量审计报告", "", f"运行编号：`{out.name}`。以本次原始文件为依据，未执行模型训练。", "",
            "## 结论与使用边界", "",
            f"历史负荷网格 {len(h):,} 点，其中缺失负荷 {h.missing_load.sum():,} 点（{h.missing_load.mean():.3%}），零负荷 {h.load_kw.eq(0).sum():,} 点。零值保留，不判定为数据错误。",
            f"测试模板 {len(t):,} 点，目标范围 {t.index.min()} 至 {t.index.max()}；现有标签 {t.load_kw.notna().sum()} 点，无法评价最终十天真实精度。", "",
            "本报告不作自动放行判断。进入下一阶段前需检查下表的high项；历史缺失值、工单语义、零负荷及突变需要后续决定处理方式。", "",
            "## 输入概况", "", "| 输入 | 原始行数 | 合法网格行 | 唯一时刻 | 冲突时刻 | 首时刻 | 末时刻 |", "|---|---:|---:|---:|---:|---|---|"]
    for p in audit.profiles:
        rows.append(f'| {p["dataset"]} | {p["input_rows"]} | {p["valid_grid_rows"]} | {p["unique_times"]} | {p["conflict_keys"]} | {p["start"]} | {p["end"]} |')
    rows += ["", "## 规则结果", "", "仅展示影响数量大于零的检查；完整通过项和分母见 quality_checks.csv。计数可能重叠。", "",
             "| 输入 | 检查 | 数量/分母 | 比例 | 等级 | 解释与影响 |", "|---|---|---:|---:|---|---|"]
    for c in audit.checks:
        if c["affected"]:
            rate = f'{c["rate"]:.3%}' if c["rate"] is not None else "不适用"
            rows.append(f'| {c["dataset"]} | {c["rule"]} | {c["affected"]}/{c["denominator"]} | {rate} | {c["severity"]} | {c["detail"]} |')
    monthly = audit.monthly
    rows += ["", "## 时间分布与异常标记", "",
             f"缺失最多月份：{monthly.missing_points.idxmax()}，{monthly.missing_points.max()}点。完整月分布见 monthly_quality.csv。",
             f"相邻突变阈值为 {audit.jump_threshold:.2f} kW（max[配置绝对下限，中位数 + 倍数×1.4826×MAD]）；仅比较网格相邻且都有数值的点。标记 {audit.aligned['train'].flag_jump.sum()} 个变化终点。",
             "阈值来自全历史，仅为离线质量诊断；不自动删除、平滑或用于预测特征。突变可能是正常事件，成因待4.2核验。", "",
             "## 标准化与追溯", "",
             "- 原始文件只读，运行前后逐文件SHA-256校验一致。",
             "- 相同时间相同内容仅合并规范表；原始记录表保留全部行和来源行号。冲突时点不平均、不任选，规范字段置空。",
             "- 完整历史与预测负荷网格不填补数值；天气按自然日重复映射，工单仅匹配准确事件时点。",
             "- 完整测试天气保留；forecast_weather.csv仅包含预测十天，范围外日期没有被删出完整表。",
             "- 工单导出不包含人员字段或原始整行文本，问题明细只定位行号。",
             "- 时间解释为Asia/Shanghai本地时间是配置假设，来源没有时区信息；本次未作时区转换。", "",
             "## 后续动作", "",
             "1. 4.2核实工单状态、事件时间含义与可能持续区间。",
             "2. 结合工单与原始来源分析零负荷、突变和缺失集中日期；没有依据不做自动修复。",
             "3. 4.3确定时间验证协议后，在各训练窗口内选择历史填补与样本筛选策略。",
             "4. 模型接入时检查quality_checks.csv，不应把flag标记后的全部值直接视为可靠训练目标。", "",
             "## 复现", "", "在项目根目录执行：`python -m src.data_audit --config configs/data_audit.json`。每次输出独立运行目录。",
             "配置、来源文件相对路径与指纹、脚本指纹、环境和输出校验和见manifest.json；字段与规则见data_dictionary.md。"]
    (out / "report.md").write_text("\n".join(rows) + "\n", encoding="utf-8")


def run(config_path: Path) -> Path:
    config_path = config_path.resolve()
    root = config_path.parent.parent
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if cfg["frequency_minutes"] != 15 or cfg["forecast_days"] != 10:
        raise ValueError("本项目要求15分钟粒度、连续10天；修改场景需显式调整校验")
    data = (root / cfg["data_root"]).resolve()
    output = (root / cfg["output_root"]).resolve()
    cache = (root / cfg["cache_root"]).resolve()
    if output.is_relative_to(data) or cache.is_relative_to(data):
        raise ValueError("输出或缓存不得写入原始数据目录")
    sources = {name: (data / relative).resolve() for name, relative in cfg["files"].items()}
    for path in sources.values():
        if not path.is_relative_to(data) or not path.is_file():
            raise ValueError(f"数据文件不存在或越出数据根目录: {path.name}")
    before = {name: {"file": cfg["files"][name], "bytes": path.stat().st_size, "sha256": digest(path)} for name, path in sources.items()}
    audit = Audit(cfg)
    for name, path in sources.items():
        audit.ingest(name, path)
    audit.finish_checks()
    if not all(digest(sources[name]) == info["sha256"] for name, info in before.items()):
        raise RuntimeError("运行过程中原始文件发生变化，停止输出")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    out = output / run_id
    (out / "records").mkdir(parents=True)
    (out / "standardized").mkdir()
    cache.mkdir(parents=True, exist_ok=True)  # Configured reserved cache; audit itself never uses cached reads.
    for name, frame in audit.records.items():
        save_csv(frame, out / "records" / f"{name}.csv")
    for name, frame in audit.tables.items():
        save_csv(frame, out / "standardized" / f"{name}.csv", index=True)
    for part, frame in audit.aligned.items():
        save_csv(frame, out / "standardized" / f"{part}_aligned.csv", index=True)
    save_csv(pd.DataFrame(audit.checks), out / "quality_checks.csv")
    save_csv(pd.DataFrame(audit.issues, columns=ISSUE_FIELDS), out / "issues.csv")
    save_csv(pd.DataFrame(audit.profiles), out / "profiles.csv")
    save_csv(pd.DataFrame(audit.column_profiles), out / "column_profiles.csv")
    save_csv(pd.DataFrame(audit.logs), out / "transformation_log.csv")
    save_csv(audit.monthly, out / "monthly_quality.csv", index=True)
    (out / "data_dictionary.md").write_text(dictionary_text(), encoding="utf-8")
    manifest = {"run_id": run_id, "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "config": cfg, "config_sha256": digest(config_path), "script_sha256": digest(Path(__file__)),
                "sources": before, "source_hashes_unchanged": True,
                "environment": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__},
                "cache_policy": "审计每次读取原文件；仅预留可配置缓存目录，不缓存审计结果",
                "jump_threshold_kw": audit.jump_threshold, "profile": audit.profiles}
    write_report(audit, out)
    # Final check covers the whole run, including output creation.
    if not all(digest(sources[name]) == info["sha256"] for name, info in before.items()):
        raise RuntimeError("输出阶段原始文件发生变化；此运行不可作为完整审计使用")
    manifest["outputs_sha256"] = {p.relative_to(out).as_posix(): digest(p) for p in sorted(out.rglob("*")) if p.is_file()}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/data_audit.json")
    args = parser.parse_args()
    print(run(args.config))
