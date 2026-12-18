"""Task-book item2: load patterns and daily meteorological associations, descriptive only."""
from __future__ import annotations

import argparse
import json
import os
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

SEASONS = {12: "冬", 1: "冬", 2: "冬", 3: "春", 4: "春", 5: "春", 6: "夏", 7: "夏", 8: "夏", 9: "秋", 10: "秋", 11: "秋"}


def safe_corr(a, b, rank=False):
    pair = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    if rank:
        pair = pair.rank(method="average")
    if len(pair) < 3 or pair.a.std() == 0 or pair.b.std() == 0:
        return np.nan
    return float(pair.a.corr(pair.b))


def build_daily(h, minimum_nonorder=80):
    y = h.load_kw
    daily = h.resample("D").agg(expected_points=("load_kw", "size"), observed_points=("load_kw", "count"),
        observed_mean_kw=("load_kw", "mean"), observed_median_kw=("load_kw", "median"),
        observed_max_kw=("load_kw", "max"), observed_min_kw=("load_kw", "min"),
        zero_points=("load_kw", lambda x: x.eq(0).sum()), order_points=("has_order_record", "sum"),
        tmax_c=("tmax_c", "first"), tmin_c=("tmin_c", "first"), weather=("weather", "first"),
        wind_day=("wind_day", "first"), wind_night=("wind_night", "first"))
    nonorder = y.where(~h.has_order_record)
    daily["nonorder_points"] = nonorder.resample("D").count()
    daily["nonorder_mean_kw"] = nonorder.resample("D").mean()
    daily["missing_points"] = daily.expected_points - daily.observed_points
    daily["complete_actual_day"] = daily.observed_points.eq(96) & daily.expected_points.eq(96)
    daily["weather_analysis_eligible"] = daily.complete_actual_day & daily.nonorder_points.ge(minimum_nonorder) & daily[["tmax_c", "tmin_c", "weather"]].notna().all(axis=1)
    daily["weather_exclusion_reason"] = np.select(
        [~daily.complete_actual_day, daily.nonorder_points.lt(minimum_nonorder), daily[["tmax_c", "tmin_c", "weather"]].isna().any(axis=1)],
        ["incomplete_actual_day", "too_few_nonorder_points", "missing_weather"], default="eligible")
    daily["year"], daily["month"], daily["weekday"] = daily.index.year, daily.index.month, daily.index.dayofweek
    daily["season"] = daily.month.map(SEASONS)
    daily["month_day"] = daily.index.strftime("%m-%d")
    daily["day_type"] = np.where(daily.weekday < 5, "周一至周五", "周六日")
    daily["temp_range_c"] = daily.tmax_c - daily.tmin_c
    for key, word in [("rain_flag", "雨"), ("sun_flag", "晴"), ("cloud_flag", "云")]:
        daily[key] = daily.weather.str.contains(word).astype(int)
    daily.index.name = "date"
    return daily


def paired_hours(h):
    x = h[["load_kw", "has_order_record"]].copy()
    x["hour"] = x.index.floor("h")
    good = x.groupby("hour").agg(rows=("load_kw", "size"), observed=("load_kw", "count"), orders=("has_order_record", "sum"))
    eligible = good.index[good.rows.eq(4) & good.observed.eq(4) & good.orders.eq(0)]
    x = x.loc[x.hour.isin(eligible)].copy()
    x["minute"] = x.index.minute
    wide = x.pivot(index="hour", columns="minute", values="load_kw").reindex(columns=[0, 15, 30, 45])
    result = pd.DataFrame({"boundary_kw": wide[0], "other_mean_kw": wide[[15, 30, 45]].mean(axis=1)})
    result["difference_kw"] = result.boundary_kw - result.other_mean_kw
    result["boundary_ratio"] = result.boundary_kw / result.other_mean_kw.where(result.other_mean_kw > 0)
    result["year"] = result.index.year
    return result


def matched_calendar(daily):
    """Same month-days valid in every year; remove leap-day and partial-year exposure."""
    years = sorted(daily.year.unique())
    candidates = daily.loc[daily.weather_analysis_eligible & daily.month_day.ne("02-29")].copy()
    sets = [set(candidates.loc[candidates.year.eq(year), "month_day"]) for year in years]
    common = set.intersection(*sets) if sets else set()
    panel = candidates.loc[candidates.month_day.isin(common)].copy()
    summary = panel.groupby("year").agg(matched_days=("nonorder_mean_kw", "size"),
        nonorder_daily_mean_kw=("nonorder_mean_kw", "mean"), nonorder_daily_median_kw=("nonorder_mean_kw", "median"),
        raw_daily_mean_kw=("observed_mean_kw", "mean"))
    return panel, summary


def lag_correlations(h, lags):
    result = []
    y, nonorder = h.load_kw, ~h.has_order_record
    for lag in lags:
        shifted = y.shift(lag)  # Shift full grid BEFORE dropping missing/event rows.
        valid = y.notna() & shifted.notna()
        for population, mask in [("全部有效点对", valid), ("两端均无工单点对", valid & nonorder & nonorder.shift(lag, fill_value=False))]:
            result.append({"lag_slots": lag, "lag_hours": lag / 4, "population": population,
                           "pairs": int(mask.sum()), "pearson": safe_corr(y.loc[mask], shifted.loc[mask])})
    return pd.DataFrame(result)


def weather_correlations(daily, minimum_group=3):
    d = daily.loc[daily.weather_analysis_eligible].copy()
    rows = []
    def add(scope, frame, xs=None, ys=None):
        for weather in ["tmax_c", "tmin_c", "temp_range_c"]:
            x = frame[weather] if xs is None else xs[weather]
            y = frame.nonorder_mean_kw if ys is None else ys
            pair = x.notna() & y.notna()
            rows.append({"scope": scope, "weather_variable": weather, "days": int(pair.sum()),
                         "pearson": safe_corr(x, y), "spearman": safe_corr(x, y, rank=True)})
    add("全部合格日", d)
    for year, g in d.groupby("year"):
        add(f"年份{year}", g)
    grouping = ["year", "month", "weekday"]
    counts = d.groupby(grouping).nonorder_mean_kw.transform("size")
    g = d.loc[counts >= minimum_group].copy()
    columns = ["tmax_c", "tmin_c", "temp_range_c", "nonorder_mean_kw"]
    centered = g[columns] - g.groupby(grouping)[columns].transform("mean")
    add("同年月星期组去均值", g, centered, centered.nonorder_mean_kw)
    # Differencing must not bridge excluded days or missing dates.
    full = daily[["tmax_c", "tmin_c", "temp_range_c", "nonorder_mean_kw"]].where(daily.weather_analysis_eligible)
    difference = full.diff()
    pair = daily.weather_analysis_eligible & daily.weather_analysis_eligible.shift(1, fill_value=False)
    add("相邻合格日一阶差分", daily.loc[pair], difference.loc[pair], difference.loc[pair, "nonorder_mean_kw"])
    return pd.DataFrame(rows), g.assign(centered_tmax_c=centered.tmax_c, centered_load_kw=centered.nonorder_mean_kw)


def analyze(h, cfg):
    daily = build_daily(h, cfg["minimum_nonorder_points_per_day"])
    p = h[["load_kw", "has_order_record"]].copy()
    p["slot"] = p.index.hour * 4 + p.index.minute // 15
    p["minute"] = p.index.minute
    p["weekday"] = p.index.dayofweek
    p["year"] = p.index.year
    p["season"] = pd.Series(p.index.month, index=p.index).map(SEASONS)
    p["day_type"] = np.where(p.weekday < 5, "周一至周五", "周六日")
    p["nonorder_kw"] = p.load_kw.where(~p.has_order_record)
    denominators = daily.nonorder_mean_kw.where(daily.weather_analysis_eligible)
    p["relative_load"] = p.nonorder_kw / denominators.reindex(p.index.normalize()).to_numpy()
    def profile(keys):
        return p.groupby(keys).agg(observed_points=("load_kw", "count"), all_mean_kw=("load_kw", "mean"),
            nonorder_points=("nonorder_kw", "count"), nonorder_mean_kw=("nonorder_kw", "mean"),
            relative_points=("relative_load", "count"), relative_mean=("relative_load", "mean"))
    monthly = daily.groupby(daily.index.strftime("%Y-%m")).agg(days=("observed_points", "size"),
        observed_points=("observed_points", "sum"), missing_points=("missing_points", "sum"),
        order_points=("order_points", "sum"), eligible_days=("weather_analysis_eligible", "sum"))
    complete = daily.loc[daily.weather_analysis_eligible]
    month_means = complete.groupby(complete.index.strftime("%Y-%m")).agg(nonorder_daily_mean_kw=("nonorder_mean_kw", "mean"))
    monthly = monthly.join(month_means)
    paired = paired_hours(h)
    paired_summary = paired.groupby("year").agg(paired_hours=("boundary_ratio", "count"),
        mean_difference_kw=("difference_kw", "mean"), median_boundary_ratio=("boundary_ratio", "median"))
    panel, annual = matched_calendar(daily)
    correlations, centered = weather_correlations(daily, cfg["minimum_days_per_adjustment_group"])
    w = complete.copy()
    w["temperature_bin"] = pd.cut(w.tmax_c, cfg["temperature_bin_edges_c"], include_lowest=True)
    bins = w.groupby("temperature_bin", observed=True).agg(days=("nonorder_mean_kw", "size"),
        mean_load_kw=("nonorder_mean_kw", "mean"), median_load_kw=("nonorder_mean_kw", "median"),
        q10_load_kw=("nonorder_mean_kw", lambda x: x.quantile(.1)), q90_load_kw=("nonorder_mean_kw", lambda x: x.quantile(.9)))
    bins["enough_days"] = bins.days.ge(cfg["minimum_days_per_weather_bin"])
    weather_types = w.groupby("weather").agg(days=("nonorder_mean_kw", "size"),
        mean_load_kw=("nonorder_mean_kw", "mean"), median_load_kw=("nonorder_mean_kw", "median"),
        mean_tmax_c=("tmax_c", "mean"))
    weather_types["enough_days"] = weather_types.days.ge(cfg["minimum_days_per_weather_bin"])
    winds = pd.concat([w.groupby(c).size().rename("days").reset_index().rename(columns={c: "category"}).assign(field=c) for c in ["wind_day", "wind_night"]], ignore_index=True)
    weekday_daily = complete.groupby("weekday").agg(days=("nonorder_mean_kw", "size"), mean_load_kw=("nonorder_mean_kw", "mean"), median_load_kw=("nonorder_mean_kw", "median"))
    season_year = complete.groupby(["year", "season"]).agg(days=("nonorder_mean_kw", "size"), mean_load_kw=("nonorder_mean_kw", "mean"), mean_tmax_c=("tmax_c", "mean"))
    daily_extrema = daily.loc[daily.complete_actual_day].copy()
    # Earliest tie, exact-time extrema. No interpolation for incomplete days.
    extrema = []
    for date, s in h.load_kw.groupby(h.index.normalize()):
        if date not in daily_extrema.index:
            continue
        extrema.append({"date": date, "max_kw": s.max(), "min_kw": s.min(),
                        "max_time": s.idxmax().strftime("%H:%M"), "min_time": s.idxmin().strftime("%H:%M"),
                        "min_has_order": bool(h.loc[s.idxmin(), "has_order_record"])})
    return {"daily_statistics": daily, "monthly_statistics": monthly, "daily_profile": profile(["slot"]),
        "weekday_profile": profile(["weekday", "slot"]), "daytype_profile": profile(["day_type", "slot"]),
        "seasonal_profile": profile(["season", "slot"]), "year_profile": profile(["year", "slot"]),
        "minute_statistics": profile(["minute"]), "paired_hours": paired, "paired_hour_summary": paired_summary,
        "matched_calendar_panel": panel, "matched_year_summary": annual, "lag_correlations": lag_correlations(h, cfg["lags_slots"]),
        "weather_correlations": correlations, "weather_centered_daily": centered,
        "temperature_bins": bins, "weather_categories": weather_types, "wind_categories": winds,
        "weekday_daily": weekday_daily, "year_season_daily": season_year, "daily_extrema": pd.DataFrame(extrema)}


def draw(t, out):
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"], "axes.unicode_minus": False})
    (out / "figures").mkdir()
    def save(fig, name):
        fig.tight_layout()
        fig.savefig(out / "figures" / name, dpi=145, bbox_inches="tight")
        plt.close(fig)
    def slot_axis(ax):
        ax.set_xticks([0, 16, 32, 48, 64, 80, 95], ["00:00", "04:00", "08:00", "12:00", "16:00", "20:00", "23:45"])
        ax.set_xlabel("日内时刻")
    d = t["daily_statistics"]
    fig, axes = plt.subplots(2, 1, figsize=(13, 7))
    axes[0].plot(d.index, d.observed_mean_kw, linewidth=.6, alpha=.8, label="有效观测日均值（含不完整日）")
    axes[0].plot(d.index, d.nonorder_mean_kw.where(d.weather_analysis_eligible), linewidth=.6, label="合格日未记录工单点均值")
    axes[0].set(ylabel="负荷（kW）", title="长期变化：未插值，工单与覆盖口径分开")
    axes[0].legend(fontsize=8)
    month = t["monthly_statistics"]
    axes[1].plot(pd.to_datetime(month.index), month.nonorder_daily_mean_kw, marker="o", markersize=3)
    axes[1].set(ylabel="负荷（kW）", title="逐月合格日均值；2021年仅到8月")
    save(fig, "01_long_term.png")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    p = t["daily_profile"]
    axes[0].plot(p.index, p.all_mean_kw, label="全部有效点")
    axes[0].plot(p.index, p.nonorder_mean_kw, label="未记录工单点")
    axes[0].set(ylabel="平均负荷（kW）", title="平均日内曲线：两种口径")
    axes[0].legend()
    for label, g in t["daytype_profile"].reset_index().groupby("day_type"):
        axes[1].plot(g.slot, g.relative_mean, label=label)
    axes[1].set(ylabel="负荷 / 当天未记录工单点均值", title="日内形状：按日水平归一化，不含工单点")
    axes[1].legend()
    for ax in axes: slot_axis(ax)
    save(fig, "02_daily_shapes.png")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    w = t["weekday_daily"]
    axes[0].bar(w.index, w.mean_load_kw / 1000, color="#2563eb")
    axes[0].set_xticks(range(7), ["周一", "周二", "周三", "周四", "周五", "周六", "周日"])
    axes[0].set(ylabel="日均负荷（MW）", title="星期分布：合格日、未记录工单点")
    for season, g in t["seasonal_profile"].reset_index().groupby("season"):
        axes[1].plot(g.slot, g.relative_mean, label=season)
    axes[1].set(ylabel="相对当天均值", title="季节日内形状：不同季节天数不等")
    slot_axis(axes[1]); axes[1].legend()
    save(fig, "03_week_and_season.png")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    annual = t["matched_year_summary"]
    axes[0].bar(annual.index.astype(str), annual.nonorder_daily_mean_kw / 1000, color="#0f766e")
    for i, r in enumerate(annual.itertuples()):
        axes[0].text(i, r.nonorder_daily_mean_kw / 1000 + 2, f"n={r.matched_days}", ha="center")
    axes[0].set(ylabel="日均负荷（MW）", title="共同月日的匹配比较；不含2月29日")
    p = t["paired_hour_summary"]
    axes[1].bar(p.index.astype(str), (p.median_boundary_ratio - 1) * 100, color="#b45309")
    axes[1].axhline(0, color="black", linewidth=.7)
    axes[1].set(ylabel="整点 / 同小时其他分钟均值 − 1（%）", title="整点差异：四点完整且均无工单的小时")
    save(fig, "04_year_and_minute.png")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    lag = t["lag_correlations"]
    width = .36
    populations = list(lag.population.unique())
    for i, name in enumerate(populations):
        g = lag.loc[lag.population.eq(name)]
        axes[0].bar(np.arange(len(g)) + (i-.5)*width, g.pearson, width=width, label=name)
    axes[0].set_xticks(range(len(g)), [f"{v:g}小时" for v in g.lag_hours])
    axes[0].set(ylim=(0, 1), ylabel="Pearson相关系数", title="完整网格上的历史滞后关系")
    axes[0].legend(fontsize=8)
    peaks = t["daily_extrema"]
    for column, label, color in [("max_time", "峰值", "#2563eb"), ("min_time", "谷值", "#b45309")]:
        hour = peaks[column].str[:2].astype(int)
        counts = hour.value_counts().reindex(range(24), fill_value=0)
        axes[1].plot(counts.index, counts.to_numpy(), marker="o", markersize=3, label=label, color=color)
    axes[1].set(xlabel="出现小时", ylabel="完整日数量", title="每日极值出现时间；并列取最早")
    axes[1].legend()
    save(fig, "05_lags_and_extrema.png")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    eligible = d.loc[d.weather_analysis_eligible]
    for year, g in eligible.groupby("year"):
        axes[0].scatter(g.tmax_c, g.nonorder_mean_kw / 1000, s=9, alpha=.35, label=str(year))
    axes[0].set(xlabel="日最高温（℃）", ylabel="未记录工单点日均负荷（MW）", title="天气关联：一日一个样本，按年份区分")
    axes[0].legend()
    bins = t["temperature_bins"]
    axes[1].plot(range(len(bins)), bins.mean_load_kw / 1000, marker="o")
    for i, r in enumerate(bins.itertuples()):
        axes[1].text(i, r.mean_load_kw / 1000 + 1.5, f"n={r.days}", ha="center", fontsize=8)
    bin_labels = [f"≤{x.right:g}" if i == 0 else f">{x.left:g}" if i == len(bins)-1 else f"({x.left:g}, {x.right:g}]" for i, x in enumerate(bins.index)]
    axes[1].set_xticks(range(len(bins)), bin_labels, rotation=25)
    axes[1].set_ylim(top=bins.mean_load_kw.max()/1000 + 9)
    axes[1].set(xlabel="最高温分箱（℃）", ylabel="日均负荷（MW）", title="温度分箱均值：混合年份，非因果曲线")
    save(fig, "06_temperature.png")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    centered = t["weather_centered_daily"]
    axes[0].scatter(centered.centered_tmax_c, centered.centered_load_kw / 1000, s=9, alpha=.3)
    axes[0].axhline(0, color="black", linewidth=.6); axes[0].axvline(0, color="black", linewidth=.6)
    axes[0].set(xlabel="最高温相对同年月星期组均值（℃）", ylabel="负荷相对同组均值（MW）", title="组内去均值：不等于消除全部混杂")
    categories = t["weather_categories"].loc[lambda x: x.enough_days].sort_values("days", ascending=False).head(8)
    axes[1].barh(categories.index[::-1], categories.mean_load_kw.iloc[::-1] / 1000, color="#0f766e")
    for i, r in enumerate(categories.iloc[::-1].itertuples()):
        axes[1].text(r.mean_load_kw/1000 + 2, i, f"n={r.days}", va="center", fontsize=8)
    axes[1].set_xlim(right=categories.mean_load_kw.max()/1000 * 1.15)
    axes[1].set(xlabel="日均负荷（MW）", title="样本最多的合格天气类别（前8）")
    save(fig, "07_adjusted_weather.png")


def report(t, cfg, out, root):
    d = t["daily_statistics"]
    eligible = d.loc[d.weather_analysis_eligible]
    p = t["daily_profile"]
    lag = t["lag_correlations"]
    corr = t["weather_correlations"]
    paired = t["paired_hours"]
    annual = t["matched_year_summary"]
    fmt = lambda v: "不定义" if pd.isna(v) else f"{v:.4f}"
    rows = ["# 任务书第2项：数据清洗与探索分析补全", "",
        "## 主要结论", "",
        f"本次覆盖{len(d)}个自然日，其中{int(d.complete_actual_day.sum())}日真实负荷完整；{len(eligible)}日满足天气分析口径。原始零值和未解释突变均保留，未填补真实负荷、未训练或选择模型。",
        f"未记录工单点平均日内曲线的最高槽为{int(p.nonorder_mean_kw.idxmax())//4:02d}:{int(p.nonorder_mean_kw.idxmax())%4*15:02d}，最低槽为{int(p.nonorder_mean_kw.idxmin())//4:02d}:{int(p.nonorder_mean_kw.idxmin())%4*15:02d}；这是全期平均形状，不是未来某天的极值预测。",
        f"在{len(paired)}个四点完整且均无工单的小时内，整点相对同小时其他三点均值的比值中位数为{paired.boundary_ratio.median():.4f}；成因未知，不能当作采样错误修正。", "",
        "天气与负荷的关联随年份和控制口径变化；完整结果同时提供原始日级、分年份、同年月星期组去均值和相邻日差分，不把相关系数解释为因果贡献。", "",
        "## 1. 数据范围、单位与口径", "",
        "使用4.1已审计的历史15分钟网格，负荷单位kW。图中部分长期/天气图转为MW以便阅读（1MW=1000kW）。不使用测试期空负荷计算规律。",
        f"天气分析：每天96个负荷点完整，且未记录工单的有效点不少于{cfg['minimum_nonorder_points_per_day']}个，天气必要字段完整；日均负荷指这些未记录工单点的均值。天气每自然日只计一次，不将重复到96槽的天气伪装成96个独立样本。",
        "未记录工单不等于确认正常运行。周一至周五/周六日仅是日历分组，没有地区与节假日/调休表，不称真实工作日与休息日。",
        "排除工单点和不完整日只用于明确标注的诊断子集；全部观测仍保留供主评价，不据EDA删窗、删日或修改960点目标。", "",
        "天气分析日筛选按顺序分配为互斥原因：" + "；".join(f"{name}={count}日" for name, count in d.weather_exclusion_reason.value_counts().items()) + "。详细标记见daily_statistics.csv。", "",
        "## 2. 长期水平与可比年度", "", "![长期水平](figures/01_long_term.png)", "",
        "2021年仅到8月，全年平均不能与2018—2020直接比较。下表仅匹配每年都满足口径的相同月日，排除2月29日；每年样本天数相同。星期、天气和未登记事件仍可能不同，不把年度差异归因于某个具体原因。", "",
        "| 年份 | 匹配日数 | 未记录工单点日均值的均值(kW) | 日均值中位数(kW) |", "|---|---:|---:|---:|"]
    for year, r in annual.iterrows():
        rows.append(f"| {year} | {r.matched_days:.0f} | {r.nonorder_daily_mean_kw:.2f} | {r.nonorder_daily_median_kw:.2f} |")
    panel = t["matched_calendar_panel"]
    rows += ["", f"本次共同月日范围为{panel.month_day.min()}至{panel.month_day.max()}，中间并非所有月日都满足交集条件；因此该表不能代表完整年度平均。具体月日见matched_calendar_panel.csv。",
        "完整的逐月覆盖、均值及各年季节统计见monthly_statistics.csv和year_season_daily.csv。负荷水平存在跨期变化，支持后续比较训练历史长度与近期权重，但EDA本身不能选出最优策略。", "",
        "## 3. 日内、星期、季节与分钟结构", "",
        "![日内曲线](figures/02_daily_shapes.png)", "", "![星期和季节](figures/03_week_and_season.png)", "",
        "归一化曲线用该日未记录工单点均值作为分母，再对有效非工单时刻汇总，目的是区分日内形状与绝对水平。该分母包含当日事后信息，不能直接作为未来特征。", "",
        "| 星期(0=周一) | 合格日数 | 未记录工单点日均负荷(kW) |", "|---|---:|---:|"]
    for weekday, r in t["weekday_daily"].iterrows():
        rows.append(f"| {weekday} | {r.days:.0f} | {r.mean_load_kw:.2f} |")
    rows += ["", "![年度匹配与整点配对](figures/04_year_and_minute.png)", "",
        "整点配对要求同一日期、同一小时的00/15/30/45分钟均有负荷且均无工单，减少小时与日期构成差异的干扰。它不证明存在计量错误，也不授权对整点数值做平滑。", "",
        "| 年份 | 配对小时数 | 整点减其他三点均值(kW) | 比值中位数 |", "|---|---:|---:|---:|"]
    for year, r in t["paired_hour_summary"].iterrows():
        rows.append(f"| {year} | {r.paired_hours:.0f} | {r.mean_difference_kw:.2f} | {r.median_boundary_ratio:.4f} |")
    rows += ["", "## 4. 滞后关系与每日峰谷", "", "![滞后和极值](figures/05_lags_and_extrema.png)", "",
        "| 滞后小时 | 口径 | 有效点对 | Pearson |", "|---|---|---:|---:|"]
    for r in lag.itertuples():
        rows.append(f"| {r.lag_hours:g} | {r.population} | {r.pairs} | {fmt(r.pearson)} |")
    rows += ["", "先在完整网格上移动，再排除缺失或工单端点，避免把删除记录后相邻的两点误当成15分钟滞后。不同口径分母不同，不能将系数差值解释为工单的独立因果作用。",
        f"每日峰谷仅分析{len(t['daily_extrema'])}个完整日；并列极值取最早时刻。谷值可能落在已记录工单点，不能一律解释为自然用电低谷。日峰谷结果见daily_extrema.csv。", "",
        "## 5. 气象关联及分层核对", "", "![温度](figures/06_temperature.png)", "",
        "| 口径 | 气象变量 | 日数/日对数 | Pearson | Spearman |", "|---|---|---:|---:|---:|"]
    for r in corr.itertuples():
        rows.append(f"| {r.scope} | {r.weather_variable} | {r.days} | {fmt(r.pearson)} | {fmt(r.spearman)} |")
    rows += ["", "![分组天气](figures/07_adjusted_weather.png)", "",
        f"同年月星期组去均值要求每组至少{cfg['minimum_days_per_adjustment_group']}个合格日；减去该组的温度与负荷均值后再算相关，仅减弱这些分组水平的影响，不能称消除了全部混杂。差分只比较连续两个均合格的自然日，不跨缺失/排除日连接。序列有自相关，不报告把日样本视作独立观察的显著性检验。",
        f"温度箱和天气类别附样本数；少于{cfg['minimum_days_per_weather_bin']}日标记为样本不足，仍保留在表中。天气图只展示常见且达此门槛的前8个类别，其余类别没有被删除。天气原文本类别互斥；雨/晴/云词标记可能重叠，不能求和当互斥占比。",
        "白天/夜晚风力风向保留原文本，类别分布见wind_categories.csv；目前没有将混合风力文本强行当连续数值计算相关，是否带来预测增益留待训练窗口内实验。", "",
        "## 6. 与清洗和异常处理的衔接", "",
        f"历史缺失{int(d.missing_points.sum())}点，零负荷{int(d.zero_points.sum())}点。缺失不填成真实标签；零值、突变保持原值。4.1负责接入/去重/对齐与追溯，4.2已核验工单与异常案例；本报告补齐整体规律与天气分析。",
        "处理原则：历史输入填补按各预测起点拟合；训练目标缺失不拟合；点指标使用有效真值并报告覆盖；日极值主指标只用完整日。工单按已采用项目假设作为原类别和准确时点标记，不等待额外资料，不推断持续区间。", "",
        "## 7. 对后续实验的含义", "",
        "- 日/周历史、时间槽和分钟位置值得作为候选输入；远期滞后必须回溯至预测起点前。",
        "- 比较全历史、近期历史、近期加权，并用开发时间窗口判断，而不是按全期EDA结果直接选策略。",
        "- 天气可用性按题设假定已知；它的增益需要同样天气输入的强对照证明，不能由日级相关系数直接推定。",
        "- 工单点和未记录工单点分层报告，但保留全部有效真值作为主评价；联合关注曲线与峰谷时间。",
        "- 所有全期均值、去均值结果、天气关联和案例选择都是事后诊断，不能原样当作预测时已知特征或证明独立盲测。",
        "## 8. 任务书第2项交付检查", "",
        "| 要求 | 当前对应成果 |", "|---|---|",
        "| 清洗代码 | src/data_audit.py及其配置、数据字典、标准化表、问题明细 |",
        "| EDA | src/exploratory_analysis.py、本报告、统计CSV及7组图 |",
        "| 异常处理说明 | 4.1审计报告、4.2工单/异常报告，以及本报告第6节与项目假设 |",
        "| 可复现与边界 | 输入/输出指纹、独立运行目录、脚本与环境版本；不覆盖原始数据 |", "",
        "此阶段交付为脚本、报告和图表。最终整合Notebook、DOCX报告和PPT仍属于后续文档交付，不能将本报告称为全部项目已完成。", "",
        "## 复现", "", "项目根目录运行：`python -m src.exploratory_analysis --config configs/exploratory_analysis.json`。依赖同requirements-diagnostics.txt。",
        "字段与计算口径详见methods.md；manifest.json保存来源、项目假设、环境、配置及输出指纹。图表对应同名CSV汇总，源数据行数与过滤范围可检查。"]
    rows += ["", "## 关联交付物", ""]
    for label, target in [("4.1数据审计报告", root / cfg["audit_run"] / "report.md"),
                          ("数据字典", root / cfg["audit_run"] / "data_dictionary.md"),
                          ("4.2工单与异常核验报告", root / cfg["event_run"] / "report.md"),
                          ("当前项目假设", root / cfg["assumptions_file"])]:
        rows.append(f"- [{label}]({os.path.relpath(target, out).replace(chr(92), '/')})")
    rows += ["", "旧运行报告保留当时的记录；其中业务待确认表述已由当前项目假设闭合，不再等待额外资料。"]
    (out / "report.md").write_text("\n".join(rows) + "\n", encoding="utf-8")


def run(config_path):
    config_path = Path(config_path).resolve()
    root = config_path.parent.parent
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    audit = root / cfg["audit_run"]
    event = root / cfg["event_run"]
    am = json.loads((audit / "manifest.json").read_text(encoding="utf-8"))
    em = json.loads((event / "manifest.json").read_text(encoding="utf-8"))
    assumptions = root / cfg["assumptions_file"]
    assumption = json.loads(assumptions.read_text(encoding="utf-8"))
    if assumption["status"] != "adopted_by_user":
        raise ValueError("未加载采用的项目假设")
    bindings = {str(audit / "manifest.json"): digest(audit / "manifest.json"), str(event / "manifest.json"): digest(event / "manifest.json"), str(assumptions): digest(assumptions)}
    if em["input_manifest_sha256"] != digest(audit / "manifest.json"):
        raise ValueError("工单核验与数据审计不是同一数据版本")
    def verify():
        for path, sha in bindings.items():
            if digest(Path(path)) != sha: raise ValueError("输入元数据或假设已改变")
        for folder, manifest, field in [(audit, am, "outputs_sha256"), (event, em, "output_sha256")]:
            for file, sha in manifest[field].items():
                if digest(folder / file) != sha: raise ValueError(f"输入输出已改变: {file}")
        for source in am["sources"].values():
            if digest(root / am["config"]["data_root"] / source["file"]) != source["sha256"]: raise ValueError("原始数据已改变，请先重新审计")
    verify()
    h = pd.read_csv(audit / "standardized/train_aligned.csv", parse_dates=["timestamp"]).set_index("timestamp")
    if not h.index.is_unique or not h.index.equals(pd.date_range(h.index.min(), h.index.max(), freq="15min")):
        raise ValueError("历史必须为完整唯一15分钟时间网格")
    if h.has_order_record.dtype != bool or np.isinf(h.load_kw).any() or h.load_kw.lt(0).any():
        raise ValueError("输入布尔类型或负荷有效性不满足分析要求")
    t = analyze(h, cfg)
    output = (root / cfg["output_root"]).resolve()
    if any(output.is_relative_to(p.resolve()) for p in [audit, event, root / am["config"]["data_root"]]):
        raise ValueError("EDA输出不得写入输入目录")
    out = output / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8])
    out.mkdir(parents=True)
    for name, frame in t.items(): save_csv(frame, out / f"{name}.csv", index=not isinstance(frame.index, pd.RangeIndex))
    (out / "methods.md").write_text("""# 计算与文件口径

所有结果来自审计后的历史网格，未插值负荷。daily_statistics保留完整日/天气子集标记；天气关联主子集要求96个真实负荷且至少80个有效非工单点（以config为准）。每日天气只计一次。

daily_profile等表的all_mean_kw使用全部有效点，nonorder_mean_kw只排除准确工单点；relative_mean还要求该日满足天气子集条件，除以该日非工单均值。各列具有不同分母，相应*_points列保留计数。

matched_calendar_panel取各年份合格月日集合的交集并去除02-29；matched_year_summary按这些日等权比较。不是对所有日期或天气的因果配平。

paired_hours先按完整网格分小时，要求4个观测且无工单，再算00分钟/其余三点均值及差值；不跨小时或跨缺失拼接。paired_hour_summary为这些小时的年度汇总。

lag_correlations在原始网格移位后选择有效端点，非工单子集要求两个端点都没有工单。weather_correlations的Spearman用平均秩Pearson计算；去均值按year/month/weekday分组；差分只允许两个相邻合格日。相关结果无独立样本显著性声明。

temperature_bins、weather_categories以合格自然日为样本，包含样本数和enough_days标记。weather_categories使用完整原天气类别，wind_categories仅计类别日数，没有推断连续风速。

daily_extrema仅保存完整日真实峰谷，并列取最早，不插值。四季按月份划分：春3—5，夏6—8，秋9—11，冬12—2；日历周末没有调休/节假日解释。

全部全历史统计只用于事后探索；以后特征、填补、缩放和状态响应均须在各训练边界内拟合。原始真值、已有协议和模型配置保持不变。
""", encoding="utf-8")
    draw(t, out)
    report(t, cfg, out, root)
    (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "project_assumptions.json").write_text(json.dumps(assumption, ensure_ascii=False, indent=2), encoding="utf-8")
    verify()
    record = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "config_sha256": digest(config_path),
        "script_sha256": digest(Path(__file__)), "input_bindings_sha256": bindings, "source_hashes_unchanged": True,
        "historical_days": len(t["daily_statistics"]), "models_trained": 0,
        "environment": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__, "matplotlib": matplotlib.__version__},
        "output_sha256": {p.relative_to(out).as_posix(): digest(p) for p in sorted(out.rglob("*")) if p.is_file()}}
    (out / "manifest.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/exploratory_analysis.json")
    print(run(parser.parse_args().config))
