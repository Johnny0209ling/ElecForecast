"""Rebuild the eight-method seed 42 comparison with python -m round5.baseline_plots."""
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from round5.ablation_plots import BLUE, GRID, INK, LABELS, ROSE, VIOLET, plot_style, plt, ticker

RESULTS = Path(__file__).resolve().parents[1] / 'experiments' / 'round5'
WINDOWS = ['development_20200401', 'development_20200701', 'development_20201001']
METRICS = ['RMSE', 'MAE', 'MAPE_pct', 'WAPE_pct']
# The historical comparison called the fourth-round model "ours".
NAMES = {
    'round5': LABELS['B6'][0],
    'ours': '第四轮节假日版',
    'catboost': LABELS['catboost'][0],
    'ridge': 'Ridge 岭回归',
    'tide_original': '原始 TiDE',
    'sarimax_fourier': 'SARIMAX + 傅里叶周期项',
    'multiweek_mean': '最近四周同星期同槽均值',
    'seasonal_day': '前一天曲线重复',
}


def comparison(folder=RESULTS):
    data = pd.read_csv(folder / 'seeds/window_metrics.csv').query('seed == 42')
    expected = pd.MultiIndex.from_product([list(NAMES), WINDOWS])
    actual = data.set_index(['model_id', 'window_id'], verify_integrity=True).index
    if not actual.sort_values().equals(expected.sort_values()):
        raise ValueError('Expected eight methods on the same three windows')
    checks = data.groupby('window_id')[['truth_signature', 'MAPE_points']].nunique()
    if (not data.valid_points.eq(960).all() or not checks.eq(1).all().all()
            or data[['truth_signature', 'MAPE_points']].isna().any().any()
            or not np.isfinite(data[METRICS]).all().all()):
        raise ValueError('Incomplete scores or inconsistent evaluation targets')
    means = data.groupby('model_id')[METRICS].mean().sort_values('RMSE')
    saved = pd.read_csv(folder / 'seeds/seed_metrics.csv').query('seed == 42')
    np.testing.assert_allclose(means, saved.set_index('model_id').loc[means.index, METRICS],
                               atol=1e-6, rtol=0)
    windows = data.pivot(index='model_id', columns='window_id', values='RMSE')
    return means.rename(index=NAMES), windows.loc[means.index, WINDOWS].rename(index=NAMES)


def table(means, destination):
    ink = '#192C3C'
    fig = plt.figure(figsize=(14, 8))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1), ylim=(0, 1))
    ax.axis('off')
    ax.text(.034, .92, '八种负荷预测方法的开发窗口表现', color=ink, size=22, weight='bold')
    positions = [.042, .538, .689, .83, .955]
    rows = [['方法', 'RMSE ↓（kW）', 'MAE ↓（kW）', 'MAPE ↓', 'WAPE ↓']]
    for name, row in means.iterrows():
        rows.append([name, f'{row.RMSE:,.2f}', f'{row.MAE:,.2f}',
                     f'{row.MAPE_pct:.2f}%', f'{row.WAPE_pct:.2f}%'])
    for i, cells in enumerate(rows):
        y = .856 - i * .084
        ours = cells[0] == NAMES['round5']
        if ours:
            ax.add_patch(Rectangle((.03, y-.084), .94, .084, color='#E7F4F1', lw=0))
        for j, value in enumerate(cells):
            ax.text(positions[j], y-.042, value, va='center', ha='right' if j else 'left',
                    weight='bold' if ours or not i else 'normal', size=14 if i else 13,
                    color='#006757' if ours else ink)
    for i in range(len(rows)+1):
        ax.hlines(.856-i*.084, .03, .97, color=ink if i in (0, 1, len(rows)) else '#D6E1E7')
    ax.text(.034, .042, '随机种子42，2020年4、7、10月各取1—10日，三窗等权平均。各方法沿用原训练配置。',
            size=12.5, color='#486074')
    fig.savefig(destination / 'baseline_comparison.png', dpi=180)
    plt.close(fig)


def heatmap(windows, destination):
    fig, ax = plt.subplots(figsize=(12.5, 8))
    fig.subplots_adjust(left=.32, right=.965, top=.785, bottom=.055)
    fig.text(.035, .913, '三个开发窗口的预测误差', size=22, weight='bold')
    fig.text(.035, .846, '随机种子42，RMSE（kW）。颜色越浅，误差越低。粗框标出各窗口最低值。',
             size=12.5, color=VIOLET)
    cmap = LinearSegmentedColormap.from_list('rmse', ['#F6F8FC', GRID, BLUE, VIOLET, INK])
    grid = ax.imshow(windows, cmap=cmap, aspect='auto', interpolation='nearest')
    ax.set_xticks(range(3), [f'2020年{m}月1—10日' for m in (4, 7, 10)])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(windows)), windows.index)
    ax.tick_params(length=0, pad=11, labelsize=13, colors=INK)
    ax.spines[:].set_visible(False)
    for i, row in enumerate(windows.to_numpy()):
        for j, value in enumerate(row):
            best = value == windows.iloc[:, j].min()
            ax.add_patch(Rectangle((j-.5, i-.5), 1, 1, fill=False, ec='white', lw=3))
            if best:
                ax.add_patch(Rectangle((j-.48, i-.445), .96, .89, fill=False, ec=VIOLET, lw=2))
            ax.text(j, i, f'{value:,.0f}', ha='center', va='center', size=15,
                    weight='bold' if best else 'normal', color='white' if grid.norm(value) > .59 else INK)
    fig.savefig(destination / 'baseline_heatmap.png', dpi=180)
    plt.close(fig)


def baseline_curves(folder=RESULTS):
    """Join seed 42 logs by round. Only four methods have iterative traces."""
    raw = pd.read_csv(folder.parent / 'main_comparison/curves.csv').query('seed == 42')
    epochs = pd.RangeIndex(1, 301, name='epoch')
    curves = pd.DataFrame(index=epochs)
    for model in ('tide_original', 'catboost', 'ours'):
        logged = raw.loc[raw.model_id == model]
        matrix = logged.pivot(index='step', columns='window_id', values='development_RMSE')
        if (not matrix.index.equals(epochs) or set(matrix.columns) != set(WINDOWS)
                or not np.isfinite(matrix).all().all()):
            raise ValueError(f'Incomplete seed 42 history for {model}')
        curves[model] = matrix.mean(axis=1)
    latest = pd.read_csv(folder / 'curves.csv', index_col='epoch')
    if not latest.index.equals(epochs) or not np.isfinite(latest['B6']).all():
        raise ValueError('Incomplete EH-TiDE history')
    # CatBoost records raw output in both logs. Final scoring clips negatives.
    np.testing.assert_allclose(curves.catboost, latest.catboost, rtol=0, atol=1e-5)
    curves['round5'] = latest['B6']
    return curves.rename(columns=NAMES)


def rmse_plot(curves, destination):
    fig, ax = plt.subplots(figsize=(12, 7.6))
    fig.subplots_adjust(left=.115, right=.755, top=.805, bottom=.13)
    fig.text(.047, .91, '四种模型的开发窗口 RMSE', size=22, weight='bold')
    fig.text(.048, .85, '随机种子42，三个开发窗口等权平均，标注值为第300轮的RMSE（kW）。',
             color=VIOLET, size=12)
    ax.set(xlim=(1, 300), xlabel='训练轮次 / 提升轮次', ylabel='平均 RMSE（kW）')
    ax.set_xticks([1, 50, 100, 150, 200, 250, 300])
    ax.yaxis.set_major_formatter(ticker.StrMethodFormatter('{x:,.0f}'))
    ax.grid(axis='y', color=GRID, lw=.9)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8)
    ax.xaxis.labelpad = 12
    ax.yaxis.labelpad = 10
    for model, color, style, dy in [
        ('tide_original', BLUE, '-', 0), ('catboost', VIOLET, '--', 17),
        ('ours', INK, '-', 1), ('round5', ROSE, '-', -10)
    ]:
        name = NAMES[model]
        values = curves[name]
        end = values.iloc[-1]
        ax.plot(values.index, values, color=color, ls=style, lw=2.1 if model == 'round5' else 1.5)
        ax.scatter(300, end, s=32, color=color, clip_on=False, zorder=4)
        ax.annotate(f'{name}   {end:,.0f}', (300, end), xytext=(23, dy),
                    textcoords='offset points', va='center', fontsize=11.5, color=INK,
                    weight='bold' if model == 'round5' else 'normal',
                    arrowprops=dict(arrowstyle='-', color=color, lw=1.2))
    fig.savefig(destination / 'baseline_curves.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    scores, windows = comparison()
    curves = baseline_curves()
    neural = curves.columns.drop(NAMES['catboost'])
    np.testing.assert_allclose(curves.loc[300, neural], scores.loc[neural, 'RMSE'], rtol=0, atol=1e-5)
    curves.to_csv(RESULTS / 'baseline_curves.csv', float_format='%.8f', lineterminator='\n')
    scores.rename_axis('method').assign(seed=42).to_csv(
        RESULTS / 'baseline_comparison.csv', float_format='%.8f', lineterminator='\n')
    with plot_style():
        table(scores, RESULTS)
        heatmap(windows, RESULTS)
        rmse_plot(curves, RESULTS)
