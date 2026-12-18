"""4.2: descriptive order/event and missingness diagnostics; no data repair or training."""
from __future__ import annotations

import argparse
import json
import platform
import uuid
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_audit import digest, save_csv


def event_distance(index: pd.DatetimeIndex, events: pd.DatetimeIndex) -> np.ndarray:
    """Absolute nearest distance, in minutes. Infinity means no events exist."""
    points = index.asi8
    times = np.sort(events.asi8)
    if len(times) == 0:
        return np.full(len(points), np.inf)
    pos = np.searchsorted(times, points)
    left = times[np.maximum(pos - 1, 0)]
    right = times[np.minimum(pos, len(times) - 1)]
    return np.minimum(np.abs(points - left), np.abs(points - right)) / 60_000_000_000


def contiguous_runs(mask: pd.Series, frequency_minutes=15) -> pd.DataFrame:
    """A run covers observed grid slots; end_exclusive clarifies elapsed duration."""
    result = []
    idx = mask.index[mask.fillna(False)]
    if len(idx):
        cuts = np.r_[0, np.flatnonzero(np.diff(idx.asi8) != frequency_minutes * 60_000_000_000) + 1, len(idx)]
        for start, end in zip(cuts[:-1], cuts[1:]):
            result.append({"start": idx[start], "end": idx[end - 1], "end_exclusive": idx[end - 1] + pd.Timedelta(minutes=frequency_minutes),
                           "points": int(end - start), "duration_hours": (end - start) * frequency_minutes / 60})
    return pd.DataFrame(result, columns=["start", "end", "end_exclusive", "points", "duration_hours"])


def order_events(h: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    load, orders = h.load_kw, h.has_order_record
    e = h.loc[orders, ["load_kw", "state", "source_rows"]].copy()
    # Source rows here refer to load CSV, not order TXT. Keep both explicitly.
    e = e.rename(columns={"source_rows": "load_source_rows"})
    prev, following = load.shift(1), load.shift(-1)
    baseline = (prev + following) / 2
    neighbor_order = orders.shift(1, fill_value=False) | orders.shift(-1, fill_value=False)
    eligible = load.notna() & prev.gt(0) & following.gt(0) & ~neighbor_order
    e["previous_kw"] = prev.reindex(e.index)
    e["next_kw"] = following.reindex(e.index)
    e["neighbor_order"] = neighbor_order.reindex(e.index)
    e["neighbor_baseline_kw"] = baseline.reindex(e.index)
    e["ratio_eligible"] = eligible.reindex(e.index)
    e["ratio"] = (load / baseline).where(eligible).reindex(e.index)
    e["zero_load"] = e.load_kw.eq(0)
    e["exclusion_reason"] = np.select(
        [e.load_kw.isna(), e.neighbor_order, e.previous_kw.isna() | e.next_kw.isna(), e.previous_kw.le(0) | e.next_kw.le(0)],
        ["missing_event_load", "adjacent_order", "missing_neighbor", "nonpositive_neighbor"], default="eligible")
    expected = e.state.map({"半开": cfg["ratio_half_reference"], "全开": 0.0, "开": 0.0})
    e["reference_ratio"] = expected
    e["ratio_deviation"] = (e.ratio - expected).abs()
    e["outside_reference_band"] = e.ratio_eligible & e.ratio_deviation.gt(cfg["ratio_tolerance"])
    # Symmetric neighbors define the baseline; their mean is exactly 1 by construction.
    # Never use that tautology as recovery evidence. Compare previous and next separately.
    e["next_previous_ratio"] = (following / prev).where(eligible).reindex(e.index)
    e["neighbors_within_recovery_band"] = e.ratio_eligible & e.next_previous_ratio.sub(1).abs().le(cfg["recovery_ratio_tolerance"])
    radius = cfg["profile_radius_slots"]
    width = 2 * radius + 1
    isolated = orders.astype(int).rolling(width, center=True, min_periods=width).sum().eq(1)
    complete = load.notna().astype(int).rolling(width, center=True, min_periods=width).sum().eq(width)
    e["profile_eligible"] = (isolated & complete & eligible).reindex(e.index)
    e["year"] = e.index.year
    e["month"] = e.index.strftime("%Y-%m")
    profiles = []
    for timestamp, row in e.loc[e.profile_eligible].iterrows():
        for offset in range(-radius, radius + 1):
            t = timestamp + pd.Timedelta(minutes=offset * cfg["frequency_minutes"])
            profiles.append({"event_timestamp": timestamp, "state": row.state, "offset_minutes": offset * cfg["frequency_minutes"],
                             "load_kw": load.loc[t], "normalized_load": load.loc[t] / row.neighbor_baseline_kw})
    return e, pd.DataFrame(profiles, columns=["event_timestamp", "state", "offset_minutes", "load_kw", "normalized_load"])


def summarize_events(events, keys):
    return events.groupby(keys, dropna=False).agg(
        events=("state", "size"), observed_load=("load_kw", "count"), zero_points=("zero_load", "sum"),
        load_median_kw=("load_kw", "median"), load_q10_kw=("load_kw", lambda x: x.quantile(.1)),
        load_q90_kw=("load_kw", lambda x: x.quantile(.9)),
        ratio_eligible=("ratio_eligible", "sum"), ratio_median=("ratio", "median"),
        ratio_q10=("ratio", lambda x: x.quantile(.1)), ratio_q90=("ratio", lambda x: x.quantile(.9)),
        outside_reference_band=("outside_reference_band", "sum"),
        neighbors_within_recovery_band=("neighbors_within_recovery_band", "sum"), profile_eligible=("profile_eligible", "sum"))


def classify_points(h, mask, cfg, edge=False):
    points = h.loc[mask, ["load_kw", "state", "source_rows", "has_order_record", "delta_kw"]].copy()
    times = h.index[h.has_order_record]
    distance = event_distance(points.index, times)
    if edge:
        previous_times = points.index - pd.Timedelta(minutes=cfg["frequency_minutes"])
        distance = np.minimum(distance, event_distance(previous_times, times))
        points["previous_kw"] = h.load_kw.shift(1).reindex(points.index)
        points["previous_order_state"] = h.state.shift(1).reindex(points.index)
    points["nearest_order_minutes"] = distance
    r1, r2 = cfg["nearby_minutes"]
    points["association"] = np.select([distance == 0, distance <= r1, distance <= r2],
                                      ["exact_edge" if edge else "exact_point", f"near_{r1}m", f"near_{r2}m"], default=f"unmatched_{r2}m")
    return points


def enrich_runs(runs, h, cfg):
    runs = runs.copy()
    fields = ["previous_kw", "next_kw", "previous_state", "next_state", "orders_inside", "source_missing_points"]
    for field in fields:
        runs[field] = pd.Series(index=runs.index, dtype="object")
    for i, r in runs.iterrows():
        prev = r.start - pd.Timedelta(minutes=cfg["frequency_minutes"])
        nxt = r.end_exclusive
        runs.loc[i, "previous_kw"] = h.load_kw.get(prev, np.nan)
        runs.loc[i, "next_kw"] = h.load_kw.get(nxt, np.nan)
        runs.loc[i, "previous_state"] = h.state.get(prev, None)
        runs.loc[i, "next_state"] = h.state.get(nxt, None)
        runs.loc[i, "orders_inside"] = int(h.loc[r.start:r.end].has_order_record.sum())
        runs.loc[i, "source_missing_points"] = int(h.loc[r.start:r.end].missing_source.sum())
    return runs


def build_analysis(h, order_table, cfg):
    events, profiles = order_events(h, cfg)
    events["order_source_rows"] = order_table.source_rows.reindex(events.index)
    zero = classify_points(h, h.load_kw.eq(0), cfg)
    jumps = classify_points(h, h.flag_jump, cfg, edge=True)
    gaps = enrich_runs(contiguous_runs(h.load_kw.isna(), cfg["frequency_minutes"]), h, cfg)
    zeros = enrich_runs(contiguous_runs(h.load_kw.eq(0), cfg["frequency_minutes"]), h, cfg)
    state_runs = []
    for state in sorted(order_table.state.dropna().unique()):
        runs = contiguous_runs(h.has_order_record & h.state.eq(state), cfg["frequency_minutes"])
        runs["state"] = state
        state_runs.append(runs)
    state_runs = pd.concat(state_runs, ignore_index=True) if state_runs else pd.DataFrame()
    low_mask = h.load_kw.gt(0) & h.load_kw.lt(cfg["low_load_threshold_kw"]) & ~h.has_order_record
    lows = enrich_runs(contiguous_runs(low_mask, cfg["frequency_minutes"]), h, cfg)
    # Missing-day counts are not inferred from run start dates: a run can cross midnight.
    daily = h.assign(date=h.index.normalize()).groupby("date").agg(
        points=("load_kw", "size"), observed=("load_kw", "count"), missing=("load_kw", lambda x: x.isna().sum()),
        zero=("load_kw", lambda x: x.eq(0).sum()), orders=("has_order_record", "sum"), jumps=("flag_jump", "sum"))
    daily["complete_day"] = daily.observed.eq(96)
    monthly = daily.groupby(daily.index.strftime("%Y-%m")).agg(missing=("missing", "sum"), incomplete_days=("complete_day", lambda x: (~x).sum()))
    exclusion = events.groupby(["state", "exclusion_reason"]).size().rename("events").reset_index()
    associations = pd.concat([x.groupby("association").size().rename("count").reset_index().assign(kind=label)
                              for label, x in [("zero_point", zero), ("jump_edge", jumps)]], ignore_index=True)
    associations["share_within_kind"] = associations["count"] / associations.groupby("kind")["count"].transform("sum")
    profile_summary = profiles.groupby(["state", "offset_minutes"]).normalized_load.agg(
        count="count", median="median", q10=lambda x: x.quantile(.1), q90=lambda x: x.quantile(.9)).reset_index()
    return {"order_events": events, "state_summary": summarize_events(events, ["state"]),
            "state_by_year": summarize_events(events, ["state", "year"]), "state_by_month": summarize_events(events, ["state", "month"]),
            "ratio_exclusions": exclusion, "event_profiles": profiles, "profile_summary": profile_summary,
            "zero_points": zero, "zero_runs": zeros, "jump_edges": jumps, "associations": associations,
            "consecutive_state_records": state_runs,
            "missing_runs": gaps, "daily_quality": daily, "monthly_gaps": monthly, "low_load_nonorder_runs": lows}


def select_cases(tables, h, cfg):
    selected = []
    e = tables["order_events"]
    for state, g in e.loc[e.profile_eligible].groupby("state"):
        ref = g.ratio.median()
        t = g.ratio.sub(ref).abs().idxmin()
        selected.append({"kind": "typical_order", "label": f"典型状态：{state}", "timestamp": t})
    half = e.loc[e.state.eq("半开") & e.ratio_eligible]
    if len(half):
        selected.append({"kind": "ratio_counterexample", "label": "半开比值偏离最大的合格样本", "timestamp": half.ratio_deviation.idxmax()})
    unmatched = tables["jump_edges"].loc[lambda x: x.association.str.startswith("unmatched")].copy()
    if len(unmatched):
        unmatched["abs_delta"] = unmatched.delta_kw.abs()
        candidates = unmatched.sort_values("abs_delta", ascending=False)
        # One case per calendar day, avoiding three nearly identical events from one day.
        candidates = candidates.loc[~candidates.index.normalize().duplicated()].head(3)
        for t in candidates.index:
            selected.append({"kind": "unmatched_jump", "label": "无近邻工单的大幅变化", "timestamp": t})
    curves = []
    for i, item in enumerate(selected, 1):
        item["case_id"] = f"case_{i:02d}"
        t = item["timestamp"]
        radius = pd.Timedelta(hours=cfg["case_radius_hours"])
        g = h.loc[t - radius:t + radius, ["load_kw", "state", "has_order_record"]].reset_index()
        g["case_id"] = item["case_id"]
        curves.append(g)
    return pd.DataFrame(selected), pd.concat(curves, ignore_index=True) if curves else pd.DataFrame()


def figures(tables, cases, h, out, cfg):
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"], "axes.unicode_minus": False})
    fig_dir = out / "figures"
    fig_dir.mkdir()
    def finish(fig, name):
        fig.tight_layout()
        fig.savefig(fig_dir / name, dpi=145, bbox_inches="tight")
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    summary = tables["state_summary"]
    labels = list(summary.index)
    axes[0].bar(labels, summary.ratio_median, color=["#2563eb", "#0f766e", "#b45309"][:len(labels)])
    for i, row in enumerate(summary.itertuples()):
        if pd.notna(row.ratio_median):
            axes[0].text(i, row.ratio_median + .02, f"{row.ratio_median:.3f}\nn={row.ratio_eligible}", ha="center")
    axes[0].set(ylim=(0, 1.1), ylabel="事件负荷 / 前后邻点均值", title="状态比值：仅合格邻点样本")
    year = tables["state_by_year"].reset_index()
    for state, g in year.groupby("state"):
        axes[1].plot(g.year, g.ratio_median, marker="o", label=state)
    axes[1].set(ylim=(-.05, 1.05), xlabel="年份", ylabel="比值中位数", title="各年份状态关系（非因果）")
    axes[1].set_xticks(sorted(year.year.unique()))
    axes[1].legend()
    finish(fig, "01_state_relationship.png")
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for i, (state, g) in enumerate(tables["profile_summary"].groupby("state")):
        ax.plot(g.offset_minutes, g["median"], marker=["o", "s", "x"][i % 3], linestyle=["-", "--", ":"][i % 3], label=f'{state}（n={int(g["count"].min())}）')
    ax.axvline(0, color="black", linestyle="--", label="工单时点")
    ax.set(xlabel="相对工单时点（分钟）", ylabel="负荷 / 前后15分钟邻点均值", title="孤立且完整窗口：相对负荷中位数；不代表状态持续时间")
    ax.legend(ncol=2)
    finish(fig, "02_event_profiles.png")
    n = len(cases)
    fig, axes = plt.subplots(max(1, (n + 1) // 2), 2, figsize=(15, 3.2 * max(1, (n + 1) // 2)), squeeze=False)
    for ax, (_, case) in zip(axes.flat, cases.iterrows()):
        t = case.timestamp
        radius = pd.Timedelta(hours=cfg["case_radius_hours"])
        g = h.loc[t - radius:t + radius]
        ax.plot(g.index, g.load_kw, color="#2563eb", linewidth=1.3)
        o = g.loc[g.has_order_record]
        ax.scatter(o.index, o.load_kw, color="#b45309", marker="x", label="工单")
        ax.axvline(t, color="black", linestyle="--")
        ax.set(title=f"{case.case_id} {case.label}\n{t}", ylabel="负荷（kW）")
        ax.tick_params(axis="x", rotation=25, labelsize=8)
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    finish(fig, "03_cases.png")
    gaps = tables["missing_runs"].sort_values("points", ascending=False)
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    top = gaps.head(8).sort_values("points")
    axes[0, 0].barh(top.start.dt.strftime("%Y-%m-%d %H:%M"), top.points, color="#2563eb")
    axes[0, 0].set(xlabel="缺失点数", title="最长缺失区间（前8个）")
    month = tables["monthly_gaps"].loc[lambda x: x.missing.gt(0)]
    axes[0, 1].bar(month.index, month.missing, color="#b45309")
    axes[0, 1].tick_params(axis="x", rotation=30)
    axes[0, 1].set(ylabel="缺失点数", title="发生缺失的月份")
    for ax, (_, gap) in zip(axes[1], gaps.head(2).iterrows()):
        g = h.loc[gap.start - pd.Timedelta(hours=6):gap.end_exclusive + pd.Timedelta(hours=6)]
        ax.plot(g.index, g.load_kw, marker=".", markersize=2)
        ax.axvspan(gap.start, gap.end_exclusive, color="#d97706", alpha=.18, label="缺失区间")
        ax.set(title=f"{gap.start:%Y-%m-%d}：{gap.points}点缺失", ylabel="负荷（kW）")
        ax.tick_params(axis="x", rotation=25, labelsize=8)
        ax.legend()
    finish(fig, "04_missing_intervals.png")


def make_rules():
    return {
        "status": "descriptive_evidence_only_no_business_confirmation",
        "order_state_semantics": "unconfirmed; keep original labels; do not infer switch/equipment meaning",
        "order_time_semantics": "unconfirmed; exact-time association observed, start/end meaning unavailable",
        "order_duration": "point_only_pending_evidence; do not forward-fill to next order",
        "zero_load": "retain actual values for training/evaluation; diagnose with state features, no blanket imputation",
        "half_load": "test learned event adjustment against unified model; do not hardcode factor0.5",
        "unmatched_change": "retain actual labels in primary evaluation; no unverified deletion or correction",
        "history_missing": "candidate causal filling selected within each training cutoff under4.3 protocol",
        "target_missing": "exclude from fitting and point metrics; do not use imputed truth",
        "daily_extrema": "primary truth requires96 valid actual points; disclose excluded days and coverage",
        "availability": "future weather/planned orders known by task assumption; publication times absent",
        "diagnostic_leakage_boundary": "symmetric neighbors, all-history thresholds and case selection are retrospective diagnostics only",
    }


def report(t, cases, cfg, out, input_manifest):
    e, gaps, zero, jumps = t["order_events"], t["missing_runs"], t["zero_points"], t["jump_edges"]
    exact_zero = int(zero.association.eq("exact_point").sum())
    exact_jump = int(jumps.association.eq("exact_edge").sum())
    longest = gaps.sort_values("points", ascending=False).iloc[0] if len(gaps) else None
    rows = ["# 4.2 工单语义与异常负荷核验", "",
            "## 核心结论", "",
            f"本次历史零负荷共{len(zero)}点，其中{exact_zero}点与工单准确同刻匹配。工单状态与负荷具有很强的统计关联，零值不应被整体删除或替换。",
            f"4.1标记的{len(jumps)}次相邻大幅变化中，{exact_jump}次（{exact_jump/len(jumps):.2%}）在变化起点或终点有工单；这种匹配不构成因果证明。" if len(jumps) else "没有相邻大幅变化。",
            f"历史缺失共{int(gaps.points.sum())}点，组成{len(gaps)}个连续区间。未对任何负荷值作修改，也未训练模型。", "",
            "**业务定义仍未确认**：来源没有提供状态字典、事件开始/结束含义、持续时长或工单发布时间。以下结论为数据核验结果，不能替代业务资料确认。", "",
            "## 1. 数据范围与检查", "",
            f"输入：4.1运行`{cfg['audit_run']}`的标准化历史负荷及工单；历史范围{input_manifest['config']['train_start']}至{input_manifest['config']['train_end']}。测试负荷为空，不参与响应关系分析。",
            "检查包括状态负荷分布、无相邻工单的邻点比值、跨年份和月份稳定性、孤立事件前后曲线、零值及突变关联、连续缺失和未匹配低负荷案例。工单和输出均不含人员信息。", "",
            "## 2. 状态与负荷的对应关系", "",
            "合格比值样本要求：事件负荷非空，前后各15分钟负荷为正，且两个邻点都没有工单。比值=事件负荷/前后邻点均值；邻点使用未来信息，仅限事后诊断。", "",
            "| 状态 | 工单数 | 零值数/有效负荷数 | 合格比值数 | 比值P10 | 中位数 | P90 | 超出参考带数 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for state, r in t["state_summary"].iterrows():
        rows.append(f"| {state} | {r.events:.0f} | {r.zero_points:.0f}/{r.observed_load:.0f} | {r.ratio_eligible:.0f} | {r.ratio_q10:.4f} | {r.ratio_median:.4f} | {r.ratio_q90:.4f} | {r.outside_reference_band:.0f} |")
    rows += ["", "全部工单时点负荷分布（包括密集事件，单位kW）：", "",
             "| 状态 | 负荷P10 | 中位数 | P90 |", "|---|---:|---:|---:|"]
    for state, r in t["state_summary"].iterrows():
        rows.append(f"| {state} | {r.load_q10_kw:.2f} | {r.load_median_kw:.2f} | {r.load_q90_kw:.2f} |")
    rows += ["", f"参考带只是核查参数：半开围绕{cfg['ratio_half_reference']}、其他已知状态围绕0，允许绝对比值偏差{cfg['ratio_tolerance']}；不是错误判定或建模修正规则。完整分母及排除原因见state_summary.csv和ratio_exclusions.csv。", "",
             "![状态及年份关系](figures/01_state_relationship.png)", "",
             "### 跨年份与月份", "", "| 状态 | 年份 | 工单数 | 合格比值数 | 比值中位数 |", "|---|---:|---:|---:|---:|"]
    for (state, year), r in t["state_by_year"].iterrows():
        rows.append(f"| {state} | {year} | {r.events:.0f} | {r.ratio_eligible:.0f} | {r.ratio_median:.4f} |")
    rows += ["", "月度统计保留所有月份分组，见state_by_month.csv；少量样本月份不据此推断结构改变。没有记录的状态-月份组合不表示观察到了零次影响。", "",
             "## 3. 影响范围：时点与邻近恢复", "",
             f"聚合曲线仅使用前后{cfg['profile_radius_slots'] * cfg['frequency_minutes']}分钟内没有其他工单、窗口负荷完整且满足邻点比值条件的事件。以邻点均值归一化，两侧邻点的平均比值天然等于1，不能把这个计算恒等关系当作恢复证据。另比较后15分钟与前15分钟的负荷比，并报告分母。", "",
             "| 状态 | 邻点合格数 | 后/前负荷比接近1的数量 | 比例 | 完整孤立窗口数 |", "|---|---:|---:|---:|---:|"]
    for state, r in t["state_summary"].iterrows():
        ratio = r.neighbors_within_recovery_band/r.ratio_eligible if r.ratio_eligible else np.nan
        rows.append(f"| {state} | {r.ratio_eligible:.0f} | {r.neighbors_within_recovery_band:.0f} | {ratio:.2%} | {r.profile_eligible:.0f} |")
    rows += ["", f"接近1定义为绝对偏差不超过{cfg['recovery_ratio_tolerance']}。这是局部相似性指标，受筛选条件与自然负荷变化影响，不等于已经确定持续时长。孤立完整窗口还存在选择偏差，不能直接推广至连续或密集工单。", "",
             "![事件聚合曲线](figures/02_event_profiles.png)", "",
             f"全部零负荷形成{len(t['zero_runs'])}个连续记录区间，最长{int(t['zero_runs'].points.max()) if len(t['zero_runs']) else 0}个连续15分钟点。连续同状态工单记录见consecutive_state_records.csv；多个连续记录不等于已确认的单次检修持续区间。", "",
             "建议当前保留准确时点标记。若要扩展为持续区间，必须先获得状态切换或起止时间依据；不自动延续到下一条工单。", "",
             "## 4. 零负荷与突变关联", "",
             "| 对象 | 关联类别 | 数量 | 对象内部比例 |", "|---|---|---:|---:|"]
    for r in t["associations"].itertuples():
        rows.append(f"| {r.kind} | {r.association} | {r.count} | {r.share_within_kind:.2%} |")
    rows += ["", "变化以两个相邻时刻为一条边：任一端点有工单才归为exact_edge；近邻距离取工单到任一端点的最短距离。类别互斥。zero_point则只使用零值自身的时刻。未匹配不证明没有真实事件，也不证明采集错误。", "",
             f"正负荷低于{cfg['low_load_threshold_kw']}kW且本时点无工单的区间另列low_load_nonorder_runs.csv。这个绝对阈值只是补充筛查，用于发现可能不被单点差值标记覆盖的低负荷过程，不自动判错。", "",
             "### 典型与反例", "", "案例按明确规则选取：各状态孤立窗口中最接近比值中位数的样本；半开比值偏离最大的合格样本；每个自然日最多一例的未匹配大幅变化前三例。非随机样本，不用于估计总体发生率。", "",
             "| 案例 | 类型 | 时刻 | 说明 |", "|---|---|---|---|"]
    for r in cases.itertuples():
        rows.append(f"| {r.case_id} | {r.kind} | {r.timestamp} | {r.label} |")
    rows += ["", "![典型与反例曲线](figures/03_cases.png)", "",
             "## 5. 连续缺失与完整日覆盖", ""]
    if longest is not None:
        rows.append(f"最长区间：{longest.start}至{longest.end}，共{longest.points}点，对应{longest.duration_hours:.2f}小时的缺失槽覆盖；右开结束时刻为{longest.end_exclusive}。缺失时刻序列的首末差与覆盖时长相差一个15分钟槽。")
    rows += ["", f"共有{int((~t['daily_quality'].complete_day).sum())}个真实日不足96点，不能作为完整日峰谷真值参与主评价。跨午夜区间按实际缺失时刻分配到日期和月份，不能全部计入起始日。", "",
             "| 缺失起点 | 最后缺失点 | 点数 | 小时 | 区间内工单数 |", "|---|---|---:|---:|---:|"]
    for r in gaps.sort_values("points", ascending=False).head(10).itertuples():
        rows.append(f"| {r.start} | {r.end} | {r.points} | {r.duration_hours:.2f} | {r.orders_inside} |")
    rows += ["", "![缺失分布与长区间](figures/04_missing_intervals.png)", "",
             "缺失区间内存在工单仅表示有事件记录，无法据此确定缺失原因或缺失负荷。短缺失与长缺失应分开比较处理策略。", "",
             "## 6. 后续建模处理规则", "",
             "| 对象 | 建议 | 依据/限制 |", "|---|---|---|",
             "| 工单状态 | 保留原类别、准确时点；将统一模型与正常负荷+状态调整方案作为候选 | 数据关联强，但状态定义和持续时长未知 |",
             "| 零负荷 | 保留实际标签；使用工单信息建模 | 本数据同刻匹配，不等于所有未来零值都由同一原因产生 |",
             "| 半开比值 | 将约0.5视为候选结构先验；不硬编码为统一乘数 | 存在偏离，且邻点基准含自然变化 |",
             "| 未匹配突变 | 保留主评价真实标签，单独分层评价 | 未确定成因，不做事后删日优化 |",
             "| 历史输入缺失 | 在4.3协议下比较仅使用预测起点前信息的填补策略 | 不在此阶段选择或执行全历史填补 |",
             "| 训练目标缺失 | 不参与拟合，不用插值充当真实标签 | 无真实观测 |",
             "| 评价真实值缺失 | 点指标排除并报告覆盖率；峰谷主指标要求完整日 | 部分观测的极值不等于完整日极值 |", "",
             "## 7. 待确认项与适用边界", "",
             "- 开、全开、半开的正式定义、对应设备/资源范围，以及负荷统计口径。",
             "- 事件时间表示开始、结束、状态切换还是采样测试时点；是否有持续时长。",
             "- 工单发布时间与变更记录；天气是否为当时可获得的预报版本。当前只能按题设假设未来计划与天气已知。",
             "- 未匹配低负荷过程及长缺失的采集、停运或其他原因；没有外部证据不归因。",
             "- 工单分析使用事后邻点与全历史汇总，不能原样作为预测期特征或训练截止前未知的修正系数。",
             "- 未加载任何原始工单人员信息，输入审计目录及原始文件在运行前后均校验未变。", "",
             "## 复现与证据索引", "",
             "项目根目录执行：`python -m src.event_diagnostics --config configs/event_diagnostics.json`。",
             "来源、参数、脚本和输入/输出指纹见manifest.json；机器可读处理建议见modeling_rules.json。",
             "事件及局部曲线见order_events.csv、event_profiles.csv、case_curves.csv；分组见state_by_year.csv、state_by_month.csv；缺失和每日覆盖见missing_runs.csv、daily_quality.csv。"]
    (out / "report.md").write_text("\n".join(rows) + "\n", encoding="utf-8")


def run(config_path):
    config_path = Path(config_path).resolve()
    root = config_path.parent.parent
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if cfg["frequency_minutes"] != 15 or cfg["nearby_minutes"] != sorted(cfg["nearby_minutes"]) or len(cfg["nearby_minutes"]) != 2:
        raise ValueError("本流程要求15分钟网格和两个升序近邻距离")
    audit_dir = (root / cfg["audit_run"]).resolve()
    manifest_path = audit_dir / "manifest.json"
    input_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    def verify_sources():
        for relative, sha in input_manifest["outputs_sha256"].items():
            if digest(audit_dir / relative) != sha:
                raise ValueError(f"4.1输出指纹不一致: {relative}")
        data_root = root / input_manifest["config"]["data_root"]
        for source in input_manifest["sources"].values():
            if digest(data_root / source["file"]) != source["sha256"]:
                raise ValueError(f"原始来源已变化，应重跑4.1: {source['file']}")
    verify_sources()
    manifest_sha = digest(manifest_path)
    h = pd.read_csv(audit_dir / "standardized/train_aligned.csv", parse_dates=["timestamp"]).set_index("timestamp")
    orders = pd.read_csv(audit_dir / "standardized/train_orders.csv", parse_dates=["timestamp"]).set_index("timestamp")
    if not h.index.is_unique or not h.index.equals(pd.date_range(h.index.min(), h.index.max(), freq="15min")):
        raise ValueError("输入必须为唯一连续15分钟历史网格")
    for column in ["has_order_record", "flag_jump", "missing_source"]:
        if h[column].dtype != bool:
            raise ValueError(f"预期布尔字段: {column}")
    if orders.conflict.any():
        raise ValueError("存在工单状态冲突，需先处理或明确隔离分析策略")
    tables = build_analysis(h, orders, cfg)
    cases, curves = select_cases(tables, h, cfg)
    tables.update(cases=cases, case_curves=curves)
    output_root = (root / cfg["output_root"]).resolve()
    if output_root.is_relative_to(audit_dir) or output_root.is_relative_to((root / input_manifest["config"]["data_root"]).resolve()):
        raise ValueError("诊断输出不得写入原始数据或输入审计目录")
    out = output_root / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8])
    out.mkdir(parents=True)
    for name, frame in tables.items():
        save_csv(frame, out / f"{name}.csv", index=not isinstance(frame.index, pd.RangeIndex))
    (out / "modeling_rules.json").write_text(json.dumps(make_rules(), ensure_ascii=False, indent=2), encoding="utf-8")
    figures(tables, cases, h, out, cfg)
    report(tables, cases, cfg, out, input_manifest)
    verify_sources()
    if digest(manifest_path) != manifest_sha:
        raise ValueError("输入审计manifest在运行时发生变化")
    record = {"config": cfg, "config_sha256": digest(config_path), "script_sha256": digest(Path(__file__)),
              "input_manifest_sha256": manifest_sha, "source_hashes_unchanged": True,
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "environment": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__, "matplotlib": matplotlib.__version__},
              "business_confirmation": "unavailable; statistical diagnostics completed; definitions remain open",
              "output_sha256": {p.relative_to(out).as_posix(): digest(p) for p in sorted(out.rglob("*")) if p.is_file()}}
    (out / "manifest.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/event_diagnostics.json")
    print(run(parser.parse_args().config))
