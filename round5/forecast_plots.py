"""Render the official forecast from the shared CSVs with python -m round5.forecast_plots."""
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from round5.ablation_plots import BLUE, GRID, INK, ROSE, VIOLET, plot_style, plt

DEST = Path(__file__).resolve().parents[1] / 'experiments/final_prediction'


def read_forecast(folder):
    data = pd.read_csv(folder / 'predictions.csv', parse_dates=['timestamp'], float_precision='round_trip')
    load = data.set_index('timestamp').predicted_load_kw
    grid = pd.date_range('2021-09-01', periods=960, freq='15min')
    if not load.index.equals(grid) or not np.isfinite(load).all() or load.min() < 0:
        raise ValueError('Invalid ten-day forecast')
    daily = pd.read_csv(folder / 'daily_extrema.csv', parse_dates=['date'],
                        float_precision='round_trip').set_index('date')
    groups = load.groupby(load.index.normalize())
    if not daily.index.equals(groups.mean().index):
        raise ValueError('Mismatched dates')
    for kind in ['max', 'min']:
        np.testing.assert_array_equal(daily[f'pred_{kind}_kw'], groups.agg(kind))
        times = getattr(groups, 'idx' + kind)().dt.strftime('%H:%M')
        np.testing.assert_array_equal(daily[f'pred_{kind}_time'], times)
    return load, daily.assign(mean_kw=groups.mean())


def table(daily, folder):
    ink, green = '#192C3C', '#006757'
    fig = plt.figure(figsize=(15, 8.4))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1), ylim=(0, 1))
    ax.axis('off')
    ax.text(.034, .921, 'EH-TiDE  2021 年 9 月 1—10 日负荷预测结果', size=23, weight='bold', color=ink)
    top, h = .875, .075
    columns = [.043, .270, .466, .603, .814, .954]
    headers = ['日期', '日均负荷（kW）', '日最大负荷（kW）', '峰值时刻', '日最小负荷（kW）', '谷值时刻']
    for i, (date, row) in enumerate([(None, None), *daily.iterrows()]):
        y = top - h * (i + .5)
        cells = headers if not i else [f'9 月 {date.day} 日', f'{row.mean_kw:,.1f}', f'{row.pred_max_kw:,.1f}',
                                       row.pred_max_time, f'{row.pred_min_kw:,.1f}', row.pred_min_time]
        if i and i % 2 == 0:
            ax.add_patch(Rectangle((.03, y-h/2), .94, h, color='#F6F9FA', lw=0))
        for j, (x, label) in enumerate(zip(columns, cells)):
            highlight = i and ((date == daily.pred_max_kw.idxmax() and j in (2, 3)) or
                               (date == daily.pred_min_kw.idxmin() and j in (4, 5)))
            if highlight:
                lo, hi = {2:(.287,.481), 3:(.481,.62), 4:(.635,.829), 5:(.829,.97)}[j]
                ax.add_patch(Rectangle((lo, y-h/2), hi-lo, h, color='#E7F4F1', lw=0))
            ax.text(x, y, label, ha='right' if j else 'left', va='center', fontsize=14,
                    color=green if highlight else ink, weight='bold' if highlight or not i else 'normal')
        ax.hlines(top-i*h, .03, .97, color=ink if i < 2 else '#D6E1E7', lw=1 if i < 2 else .65)
    ax.hlines(top-11*h, .03, .97, color=ink, lw=1)
    fig.savefig(folder / 'forecast_table.png', dpi=160, facecolor='white')
    plt.close(fig)


def chart(load, daily, folder):
    fig, ax = plt.subplots(figsize=(15, 6.7))
    fig.subplots_adjust(left=.075, right=.977, bottom=.11, top=.81)
    fig.text(.043, .893, 'EH-TiDE  2021 年 9 月 1—10 日负荷预测曲线', fontsize=22, weight='bold')
    x = np.arange(len(load)) / 96
    for day in range(1, 10, 2):
        ax.axvspan(day, day+1, color=GRID, alpha=.29, lw=0)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color=GRID, linewidth=.85)
    ax.plot(x, load / 1000, color=INK, lw=1.6, label='预测负荷')
    for kind, label, color in [('max', '日峰值', ROSE), ('min', '日谷值', BLUE)]:
        loc = getattr(load.groupby(load.index.normalize()), 'idx'+kind)()
        pos = load.index.get_indexer(loc)
        values = daily[f'pred_{kind}_kw'] / 1000
        ax.scatter(x[pos], values, s=64, color=color, edgecolor='white', linewidth=1, zorder=4, label=label)
        for xi, val in zip(x[pos], values):
            ax.annotate(f'{val:.1f}', (xi, val), xytext=(-6 if xi>9.85 else 0, 10 if kind=='max' or val < 22 else -18),
                        textcoords='offset points', ha='right' if xi>9.85 else 'center', color=VIOLET,
                        fontsize=10.5, weight='bold', bbox=dict(fc='white', ec='none', alpha=.87, pad=1.1))
    ax.set(xlim=(0, 10), ylim=(0, 340), ylabel='负荷（MW）')
    ax.set_xticks(np.arange(10)+.5, [f'9 月 {i} 日' for i in range(1, 11)])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=9)
    ax.legend(loc='lower right', bbox_to_anchor=(1, 1.036), frameon=False, ncol=3, fontsize=12)
    fig.savefig(folder / 'forecast_curve.png', dpi=160, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    load, daily = read_forecast(DEST)
    with plot_style():
        table(daily, DEST)
        chart(load, daily, DEST)
