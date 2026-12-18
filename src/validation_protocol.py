"""4.3 validation windows, truth contracts and forecast metrics; no model training."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_audit import digest, save_csv


def assert_history_before(timestamps, origin):
    times = pd.DatetimeIndex(timestamps)
    if times.hasnans or (times >= pd.Timestamp(origin)).any():
        raise ValueError("历史特征来源或训练标签必须严格早于该次预测起点")


def point_metrics(actual, predicted):
    a, p = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    if a.ndim != 1 or p.shape != a.shape or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("预测必须与真实值等长，且全部有限、非负；不能跳过预测失败点")
    if np.isinf(a).any() or (a[np.isfinite(a)] < 0).any():
        raise ValueError("真实值存在非有限数值或负负荷，需先明确处理协议")
    valid = np.isfinite(a)
    av, pv = a[valid], p[valid]
    nz = av != 0
    error = np.abs(av - pv)
    n = len(av)
    return {"valid_points": n, "expected_points": len(a), "coverage": n / len(a) if len(a) else 0,
            "MAE": float(error.mean()) if n else np.nan,
            "RMSE": float(np.sqrt(np.mean((av - pv) ** 2))) if n else np.nan,
            "WAPE_pct": float(error.sum() / np.abs(av).sum() * 100) if np.abs(av).sum() else np.nan,
            "MAPE_pct": float(np.mean(error[nz] / np.abs(av[nz])) * 100) if nz.any() else np.nan,
            "MAPE_points": int(nz.sum()), "MAPE_participation": float(nz.mean()) if n else np.nan}


def daily_extrema(actual: pd.Series, predicted: pd.Series):
    rows = []
    for date, a in actual.groupby(actual.index.normalize()):
        p = predicted.reindex(a.index)
        complete = a.notna().sum() == 96
        row = {"date": date, "observed_points": int(a.notna().sum()), "complete_actual_day": bool(complete)}
        for label, extreme in [("max", "idxmax"), ("min", "idxmin")]:
            pt = getattr(p, extreme)()
            row[f"pred_{label}_kw"] = float(p.loc[pt])
            row[f"pred_{label}_time"] = pt.strftime("%H:%M")
            row[f"actual_{label}_kw"] = np.nan
            row[f"actual_{label}_time"] = None
            row[f"{label}_abs_error_kw"] = np.nan
            row[f"{label}_time_error_min"] = np.nan
            if complete:
                at = getattr(a, extreme)()
                row[f"actual_{label}_kw"] = float(a.loc[at])
                row[f"actual_{label}_time"] = at.strftime("%H:%M")
                row[f"{label}_abs_error_kw"] = float(abs(a.loc[at] - p.loc[pt]))
                row[f"{label}_time_error_min"] = abs((at - pt).total_seconds()) / 60
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate_forecast(actual: pd.Series, predicted: pd.Series):
    expected = pd.date_range(actual.index.min(), periods=960, freq="15min")
    if len(actual) != 960 or not actual.index.is_unique or not actual.index.equals(expected):
        raise ValueError("真实值必须使用完整连续十天960点网格，缺失标签保留为NaN")
    if actual.index[0] != actual.index[0].normalize() or not predicted.index.equals(actual.index):
        raise ValueError("预测从本地零点开始，且索引/顺序须与真实值完全一致")
    result = point_metrics(actual.to_numpy(), predicted.to_numpy())
    # Same times and same observed values/missingness, not merely matching row counts.
    payload = pd.DataFrame({"timestamp": actual.index, "actual": actual.to_numpy()}).to_csv(index=False)
    result["truth_signature"] = hashlib.sha256(payload.encode()).hexdigest()
    daily = daily_extrema(actual, predicted)
    complete = daily.loc[daily.complete_actual_day]
    result.update(complete_days=len(complete),
                  daily_max_MAE_kw=complete.max_abs_error_kw.mean(), daily_min_MAE_kw=complete.min_abs_error_kw.mean(),
                  peak_time_MAE_min=complete.max_time_error_min.mean(), valley_time_MAE_min=complete.min_time_error_min.mean(),
                  evaluation_status="historical" if result["valid_points"] else "no_actual_labels")
    return result, daily


def validate_score_population(scores: pd.DataFrame, expected_window_ids):
    """Prevent comparisons based on omitted windows or model-specific truth masks."""
    required = {"model_id", "window_id", "truth_signature"}
    if not required.issubset(scores):
        raise ValueError("分数表缺少模型、窗口或真值签名")
    if scores.empty or scores[list(required)].isna().any().any() or scores.duplicated(["model_id", "window_id"]).any():
        raise ValueError("分数表为空、存在重复模型窗口或缺少真值签名")
    expected = set(expected_window_ids)
    for _, group in scores.groupby("model_id"):
        if set(group.window_id) != expected:
            raise ValueError("所有模型必须包含完全相同的预定窗口，不允许遗漏失败窗口")
    if scores.groupby("window_id").truth_signature.nunique().ne(1).any():
        raise ValueError("同一窗口的模型评价真值或缺失掩码不一致")


def generate_windows(cfg):
    development = pd.date_range(cfg["development_origins"]["start"], cfg["development_origins"]["end"], freq=cfg["development_origins"]["frequency"])
    confirm = pd.DatetimeIndex(pd.to_datetime(cfg["confirmation_origins"]))
    final = pd.Timestamp(cfg["final_origin"])
    horizon = pd.Timedelta(days=cfg["forecast_days"])
    rows = []
    def add(origin, role, parent=None):
        origin = pd.Timestamp(origin)
        if origin != origin.normalize():
            raise ValueError("预测起点须为本地零点")
        name = f"{role}_{origin:%Y%m%d}" if parent is None else f"inner_{parent}_{origin:%Y%m%d}"
        rows.append({"window_id": name, "role": role, "parent_window_id": parent,
                     "origin": origin, "target_start": origin, "target_end_exclusive": origin + horizon,
                     "training_end_exclusive": origin})
        return name
    for role, origins in [("development", development), ("confirmation", confirm), ("final", [final])]:
        for origin in origins:
            parent = add(origin, role)
            for days in cfg["inner_offsets_days"]:
                inner = origin - pd.Timedelta(days=days)
                if inner + horizon > origin or days <= 0:
                    raise ValueError("内层验证目标不能达到或越过外层预测起点")
                add(inner, "inner", parent)
    windows = pd.DataFrame(rows)
    if windows.window_id.duplicated().any() or not development.is_monotonic_increasing or not confirm.is_monotonic_increasing:
        raise ValueError("窗口重复或起点未排序")
    outer = windows.loc[windows.role.ne("inner")].sort_values("origin")
    if (outer.origin.iloc[1:].reset_index(drop=True) < outer.target_end_exclusive.iloc[:-1].reset_index(drop=True)).any():
        raise ValueError("主开发、核验和最终窗口不得重叠")
    if len(development) == 0 or len(confirm) == 0 or development.max() + horizon > confirm.min() or confirm.max() + horizon > final:
        raise ValueError("开发、末段核验与最终预测的时间边界错误")
    return windows


def write_protocol(out, cfg, windows):
    outer = windows.loc[windows.role.ne("inner")]
    dev = outer.loc[outer.role.eq("development")]
    confirm = outer.loc[outer.role.eq("confirmation")]
    text = f"""# 4.3 预测场景与时间验证协议 v{cfg['version']}

本协议为后续实验固定比较口径，当前没有训练模型、选参或产生模型成绩。窗口规划可以查看真值缺失与覆盖，但不能据误差删选日期。

## 1. 主场景及项目假设

每个本地零点起点一次预测未来10天、每15分钟一点，共960点。真实负荷只允许来自起点之前；预测期不回填真实负荷。每日更新预测是项目外的可选场景，若实现必须另设实验，不混报成绩。

实际采用project_assumptions.json：工单原始类别、准确时点、不延续区间、状态效应由训练历史学习；无工单不等于正常。题设未来天气和计划工单假定已知。对称邻点诊断、全历史统计与事后异常识别不能直接作为预测特征。

## 2. 外层与内层窗口

- 开发：{len(dev)}个，每月1日起点，{dev.origin.min():%Y-%m-%d}至{dev.origin.max():%Y-%m-%d}；用于路线、特征、训练策略与组合选择。
- 末段核验：{len(confirm)}个，起点为{', '.join(confirm.origin.dt.strftime('%Y-%m-%d'))}；路线冻结后评价，不反向改选。
- 最终预测：{cfg['final_origin']}，2021-09-01至09-10，测试标签为空，不计算实际成绩。
- 每个外层和最终起点之前40天、20天，各设一个连续10天内层窗口；内层训练截止于各自起点。共{int(windows.role.eq('inner').sum())}个带父窗口标识的内层任务。
- 最短历史覆盖设为{cfg['minimum_history_days']}天，是本项目的起点可执行性门槛，不要求最终模型仅用这些天。训练历史长度仍是后续候选策略。
- 开发和核验外层目标不重叠；内层目标可与过去的其他任务重叠，允许已发生历史用于后来任务。时间可用性按各自起点判断。

**全部历史已经做过数据诊断，部分也已用于旧demo。末段只能称回顾性核验，不能称全新盲测。** 如果依据核验成绩继续修改路线，该批核验数据即纳入开发，记录协议版本和迭代，不重复声称独立测试。本项目不等待新增资料或真实负荷。

## 3. 训练与特征时间边界

每个训练样本保留样本预测起点和目标时刻。历史负荷特征来源必须严格早于样本起点；参与拟合的目标时刻严格早于该次训练截止。不能仅检查样本起点，忽略目标标签越界。

缺失填补、缩放、特征选择、状态响应估计都只在对应训练边界内拟合。预测期目标保持未知；不允许使用目标日前一天的真实负荷来预测远期日期，除非它仍在本次预测起点之前。跨越边界的滞后参照必须回溯到合法历史或使用明确的预测值，并单独说明。

最终路线冻结后，最终训练可以使用2021-09-01之前所有合法已观测标签；最终参数按同一内层规则选择。最终内层会使用7—8月的已发生标签，这是最终预测阶段的合法历史，不改变此前回顾性核验的分数或选型结论。

特征组可用性见feature_availability.csv。此时定义的是输入契约，具体特征和填补方法将在后续实验实现。

## 4. 真值与覆盖

evaluation_points.csv固定每个任务960个时刻、原始观测值和有效掩码；缺失目标不插值。保留零值与未解释突变；负负荷或无限值存在时应报错并重新明确协议，不静默删点。

主指标使用同一窗口全部有效真实点。预测必须960点完整、有限、非负；不能因模型缺预测而减少评价分母。比较时校验完整窗口集合及真值签名，失败窗口不得省略。

每日峰谷主指标仅使用有96个实际负荷点的完整日；并列极值取最早时刻。时间误差为同一天内两个时刻的绝对分钟差，不使用循环时间距离。缺失日仍保留点级评价及覆盖信息。

核对结果：所有{len(windows)}个窗口任务时间边界、历史长度和所需天气检查通过；详细有效点数、工单类别和完整日数见windows.csv。主开发和核验窗口含缺失日期，已保留，未因缺失或异常排除整窗。

## 5. 指标定义

| 指标 | 定义及口径 |
|---|---|
| MAE | 有效真实点的绝对误差均值，kW |
| RMSE | 有效真实点的平方误差均值再开方，kW |
| WAPE | 绝对误差之和/真实值绝对值之和×100%；全零真值时不定义 |
| MAPE | 非零真实点的绝对百分比误差均值；同时报告参与点数及比例，近零值可能放大结果 |
| 峰谷数值误差 | 完整日最大/最小负荷的绝对误差，kW |
| 峰谷时间误差 | 完整日最大/最小值出现时刻的绝对分钟差 |

主排名使用开发窗口RMSE的算术平均，各窗口等权。另报合并有效点RMSE、MAE、WAPE，不把“均值RMSE”与“合并RMSE”混用。峰谷指标按所有完整的任务日汇总，不先平均各窗口均值。最终未知期只输出预测，不输出伪造精度。

## 6. 模型选择和退化检查

5.1先固定一个树模型参考基线并保存配置。所有候选在相同外层窗口比较，先按平均窗口RMSE，再按平均窗口WAPE、模型标识排序。调参预算和搜索范围在每轮实验前记录；不能逐窗口拼接最优算法冒充一个可部署路线。

自动替换参考基线须满足：平均窗口RMSE严格下降，且平均窗口WAPE、最差窗口RMSE、每日最大/最小值MAE及峰谷时刻MAE均不退化（仅允许1e-9数值容差）。这是项目保守选择约定，不是统计显著性检验。

若候选存在指标取舍，保留候选完整成绩，明确退化项；默认不自动替换参考基线。若后续选择改变优先级，须在重新比较前更新规则版本并披露，不能悄悄只报告有利指标。缺少可比完整日或指标不可定义时不宣称通过该约束。

末段核验只检查已冻结路线及预先声明的对照；不因为某候选在核验上更好就反向改选。核验前每次按既定内层规则选参数是允许的，外层未来真值仍不可用于当次选参。

## 7. 输出与下一步

- windows.csv：所有开发/核验/最终及其内层任务、训练截止、目标范围和数据覆盖。
- evaluation_points.csv：固定逐点真值、掩码、预测距离、完整日与工单信息；这是评价证据，不能整体作为训练特征。
- feature_availability.csv：历史、日历、天气、工单及禁止的事后诊断来源约束。
- protocol.json、project_assumptions.json、manifest.json：规则、实际假设、来源和输出指纹。
- src.validation_protocol：训练截止检查、960点预测契约、指标、完整日峰谷与比较样本一致性检查。

下一步5.1运行简单基线和固定树模型，形成参考成绩；随后5.2与第6节优化样本构造和特征，再开展候选模型搜索。4.3仅建立并验证协议，不训练模型。

复现：`python -m src.validation_protocol --config configs/validation_protocol.json`。当前代码与完整输入指纹绑定，每次输出独立目录。
"""
    (out / "protocol.md").write_text(text, encoding="utf-8")


def run(config_path):
    config_path = Path(config_path).resolve()
    root = config_path.parent.parent
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if cfg["forecast_days"] != 10 or cfg["frequency_minutes"] != 15:
        raise ValueError("任务书规定连续10天、15分钟粒度")
    assumption_path = root / cfg["assumptions_file"]
    assumptions = json.loads(assumption_path.read_text(encoding="utf-8"))
    if assumptions["status"] != "adopted_by_user" or assumptions["order_duration_policy"] != "no_forward_fill_no_inferred_interval":
        raise ValueError("项目假设状态或准确时点约定不匹配")
    assumptions_sha = digest(assumption_path)
    audit = root / cfg["audit_run"]
    manifest = json.loads((audit / "manifest.json").read_text(encoding="utf-8"))
    manifest_sha = digest(audit / "manifest.json")
    def verify():
        if digest(audit / "manifest.json") != manifest_sha or digest(assumption_path) != assumptions_sha:
            raise ValueError("输入审计或项目假设在运行期间改变")
        for file, sha in manifest["outputs_sha256"].items():
            if digest(audit / file) != sha:
                raise ValueError(f"审计输出已改变: {file}")
        for source in manifest["sources"].values():
            if digest(root / manifest["config"]["data_root"] / source["file"]) != source["sha256"]:
                raise ValueError("原始数据已变化，需重跑审计")
    verify()
    history = pd.read_csv(audit / "standardized/train_aligned.csv", parse_dates=["timestamp"]).set_index("timestamp")
    future = pd.read_csv(audit / "standardized/test_aligned.csv", parse_dates=["timestamp"]).set_index("timestamp")
    h = pd.concat([history, future]).sort_index()
    if not h.index.is_unique or not h.index.equals(pd.date_range(h.index.min(), h.index.max(), freq="15min")):
        raise ValueError("历史与最终预测网格应连续且唯一")
    if np.isinf(h.load_kw).any() or h.load_kw.lt(0).any():
        raise ValueError("负荷存在尚未约定处理的无限值或负值")
    windows = generate_windows(cfg)
    points = []
    for i, row in windows.iterrows():
        idx = pd.date_range(row.origin, periods=960, freq="15min")
        if not idx.isin(h.index).all():
            raise ValueError(f"窗口超出已审计网格: {row.window_id}")
        if (row.origin - history.index.min()).days < cfg["minimum_history_days"]:
            raise ValueError(f"历史长度不足: {row.window_id}")
        truth = h.reindex(idx)
        if truth[["tmax_c", "tmin_c", "weather"]].isna().any().any():
            raise ValueError(f"目标天气不完整: {row.window_id}")
        if row.role != "final" and idx.max() >= pd.Timestamp(cfg["final_origin"]):
            raise ValueError("历史窗口不能使用最终未知目标")
        actual = truth.load_kw
        if row.role != "final" and actual.notna().sum() == 0:
            raise ValueError("历史评价窗口没有有效真值")
        if row.role == "final" and actual.notna().any():
            raise ValueError("最终模板出现真实标签，需更新协议说明")
        day_counts = actual.groupby(idx.normalize()).count()
        valid_days = day_counts.index[day_counts.eq(96)]
        train_truth = history.loc[history.index < row.origin, "load_kw"].dropna()
        assert_history_before(train_truth.index, row.origin)
        windows.loc[i, "expected_points"] = 960
        windows.loc[i, "observed_points"] = int(actual.notna().sum())
        windows.loc[i, "missing_points"] = int(actual.isna().sum())
        windows.loc[i, "complete_actual_days"] = len(valid_days)
        windows.loc[i, "zero_points"] = int(actual.eq(0).sum())
        windows.loc[i, "order_points"] = int(truth.has_order_record.sum())
        windows.loc[i, "available_history_labels"] = len(train_truth)
        windows.loc[i, "last_available_history_label"] = str(train_truth.index.max())
        for state in assumptions["order_states"]:
            windows.loc[i, "order_state_" + state] = int(truth.state.eq(state).sum())
        frame = pd.DataFrame({"window_id": row.window_id, "role": row.role, "origin": row.origin,
                              "timestamp": idx, "horizon_day": (idx.normalize() - row.origin).days + 1,
                              "actual_load_kw": actual.to_numpy(), "valid_truth": actual.notna().to_numpy(),
                              "complete_actual_day": idx.normalize().isin(valid_days),
                              "has_order_record": truth.has_order_record.to_numpy(), "state": truth.state.to_numpy()})
        points.append(frame)
    for column in ["expected_points", "observed_points", "missing_points", "complete_actual_days", "zero_points", "order_points", "available_history_labels"] + ["order_state_" + s for s in assumptions["order_states"]]:
        windows[column] = windows[column].astype(int)
    availability = pd.DataFrame([
        ["historical_load", "source_timestamp < sample_origin; training_target_timestamp < fit_cutoff", "fit_on_training_only"],
        ["calendar", "target_timestamp deterministically known at origin", "no_target_fitting"],
        ["provided_weather", "target-date values assumed known at origin", "fit_transforms_on_training_only"],
        ["provided_orders", "exact target-time planned state assumed known; no forward_fill", "learn_effects_on_training_only"],
        ["diagnostic_neighbors_and_full_history_statistics", "retrospective_only; prohibited_as_prediction_input", "not_allowed"],
    ], columns=["source_group", "availability_rule", "fitting_rule"])
    output_root = (root / cfg["output_root"]).resolve()
    if output_root.is_relative_to(audit.resolve()) or output_root.is_relative_to((root / manifest["config"]["data_root"]).resolve()):
        raise ValueError("协议输出不得写入审计或原始数据目录")
    out = output_root / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8])
    out.mkdir(parents=True)
    save_csv(windows, out / "windows.csv")
    save_csv(pd.concat(points, ignore_index=True), out / "evaluation_points.csv")
    save_csv(availability, out / "feature_availability.csv")
    (out / "protocol.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "project_assumptions.json").write_text(json.dumps(assumptions, ensure_ascii=False, indent=2), encoding="utf-8")
    write_protocol(out, cfg, windows)
    verify()
    record = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "config_sha256": digest(config_path),
              "script_sha256": digest(Path(__file__)), "input_audit_manifest_sha256": manifest_sha,
              "assumptions_sha256": assumptions_sha, "input_hashes_unchanged": True,
              "window_counts": windows.role.value_counts().to_dict(), "models_trained": 0,
              "environment": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__},
              "output_sha256": {p.relative_to(out).as_posix(): digest(p) for p in sorted(out.rglob("*")) if p.is_file()}}
    (out / "manifest.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/validation_protocol.json")
    print(run(parser.parse_args().config))
