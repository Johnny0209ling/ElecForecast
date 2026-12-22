"""Render the Round 5 comparison and learning curves from scored aggregates."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
from pathlib import Path
import pandas as pd
from matplotlib.patches import Rectangle

from round5.run import ablation_variants

# Reference palette for charts only. The report table keeps its own styling.
GRID, BLUE, LILAC, ROSE = '#DDE6F3', '#7FA4C8', '#B59BC8', '#D08AB6'
MINT, VIOLET, INK = '#8FB79B', '#6A5A8F', '#3F345B'
GRAY = VIOLET


def blend(color, other, fraction):
    a, b = matplotlib.colors.to_rgb(color), matplotlib.colors.to_rgb(other)
    return tuple(x + (y - x) * fraction for x, y in zip(a, b))



# Long and short display names, and a consistent color for each model.
LABELS = {
    'catboost': ('CatBoost', 'CatBoost', VIOLET),
    'tide2_plain': ('TiDE 基础版', '基础版', LILAC),
    'tide2_event': ('TiDE + 工单分支', '工单分支版', MINT),
    'tide2_holiday': ('TiDE + 节假日', '节假日版', INK),
    'A2': ('TiDE + 工单分支 + 节假日', '组合版', BLUE),
    'B6': ('EH-TiDE', 'EH-TiDE', ROSE),
}


@plt.rc_context({'text.color': '#192C3C'})
def table(means, destination):
    INK, GRAY = '#192C3C', '#486074'
    models = list(means.index)
    fig = plt.figure(figsize=(16, 7.5 if 'catboost' in models else 6.65))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1), ylim=(0, 1))
    ax.axis('off')
    ax.text(.032, .92, '模型对比与 TiDE 消融实验', fontsize=23, weight='bold', va='center')
    columns = [.039, .321, .424, .528, .735, .861, .965]
    headings = ['模型', '工单分支', '节假日特征', '残差修正', 'RMSE ↓（kW）', 'MAE ↓（kW）', 'MAPE ↓']
    top, height = .838, .63 / (len(models) + 1)
    specs = ablation_variants()
    specs['catboost'] = dict(event_branch=False, holiday_features=False)
    for i, model in enumerate([None, *models]):
        y = top - (i + .5) * height
        color = '#006757' if model == 'B6' else INK
        if model == 'B6':
            ax.add_patch(Rectangle((.029, y - height/2), .944, height, color='#E7F4F1', lw=0))
        cells = headings
        if model:
            spec = specs[model]
            flags = (spec.get('event_branch', True), spec.get('holiday_features', True),
                     spec.get('adapter') == 'holiday_residual')
            row = means.loc[model]
            cells = [LABELS[model][0], *['✓' if enabled else '–' for enabled in flags],
                     f'{row.RMSE:,.0f}', f'{row.MAE:,.0f}', f'{row.MAPE_pct:.2f}%']
        for j, (x, value) in enumerate(zip(columns, cells)):
            mark = model and 1 <= j <= 3
            ax.text(x, y, value, ha='left' if not j else 'center' if j <= 3 else 'right',
                    va='center', weight='bold' if model in (None, 'B6') else 'normal',
                    fontsize=17 if mark else 14 if model else 12.5,
                    color=('#007569' if value == '✓' else '#92A2AF') if mark else color,
                    fontfamily='DejaVu Sans' if mark else None)
    for i in range(len(models) + 2):
        ax.hlines(top - height*i, .029, .973, color=INK if i in (0, 1, len(models) + 1) else '#D6E1E7', lw=1)
    ax.text(.032, .133, '2020 年 4、7、10 月各取 1—10 日，三个开发窗口等权平均。随机种子为 42，各组均取第 300 轮结果。',
            color=GRAY, fontsize=12.5)
    ax.text(.032, .064, '各模型均保留常规工单字段。工单分支指独立网络，残差修正仅用于节假日。各模型的训练设置见逐窗指标表。',
            color=GRAY, fontsize=12.5)
    fig.savefig(destination / 'comparison.png', dpi=150)
    plt.close(fig)


def learning_curves(curves, destination):
    if curves.index.tolist() != list(range(1, 301)) or curves.isna().any().any():
        raise ValueError('Expected complete curves for rounds 1 through 300')
    fig, ax = plt.subplots(figsize=(9.6, 7.2))
    fig.subplots_adjust(left=.135, right=.955, top=.80, bottom=.20)
    fig.text(.045, .905, '开发集平均 RMSE 随训练轮次的变化', size=21, weight='bold')
    fig.text(.046, .845, '2020 年 4、7、10 月三个开发窗口等权平均，误差越低越好。', color=GRAY, size=12)
    ax.spines[:].set_visible(False)
    ax.grid(axis='y', color=GRID, lw=.9)
    ax.tick_params(length=0, pad=8)
    ax.set(xlim=(1, 300), xticks=[1, 50, 100, 150, 200, 250, 300])
    ax.set_xlabel('训练轮次', labelpad=9)
    ax.set_ylabel('平均 RMSE（kW）', labelpad=9)
    ax.yaxis.set_major_formatter(ticker.StrMethodFormatter('{x:,.0f}'))
    for key in curves:
        _, label, color = LABELS[key]
        ax.plot(curves.index, curves[key], color=color, label=label,
                ls='--' if key == 'catboost' else '-', lw=2.2 if key == 'B6' else 1.5)
    ax.legend(loc='upper right', ncol=2, frameon=False, handlelength=3, labelspacing=1)
    note = ('曲线中仅 TiDE 将负预测值截为零。主表对所有模型的第 300 轮预测统一做非负截断。'
            if 'catboost' in curves else '主表按第 300 轮预测评分。')
    fig.text(.046, .042, note, size=11.5, color=GRAY)
    fig.savefig(destination / 'curves.png', dpi=160)
    plt.close(fig)


def daily_changes(daily, destination):
    from matplotlib.colors import LinearSegmentedColormap, CenteredNorm

    errors = daily.pivot(index='date', columns='model_id', values='RMSE')
    delta = errors['A2'] - errors['B6']
    delta.index = pd.to_datetime(delta.index)
    values = delta.to_frame('delta').pivot_table(
        index=delta.index.month, columns=delta.index.day, values='delta', aggfunc='first')
    if (values.index.tolist() != [4, 7, 10] or values.columns.tolist() != list(range(1, 11))
            or values.isna().any().any() or len(delta) != 30):
        raise ValueError('Expected 30 matched development days')
    fig, ax = plt.subplots(figsize=(14, 5.3))
    fig.subplots_adjust(left=.087, right=.965, top=.675, bottom=.218)
    fig.text(.04, .875, '节假日残差修正前后的逐日 RMSE 变化', fontsize=21, weight='bold')
    fig.text(.041, .785, '组合版 RMSE − EH-TiDE RMSE（kW）', color=GRAY, fontsize=12)
    lower, higher = blend(MINT, INK, .59), blend(ROSE, INK, .52)
    fig.text(.60, .785, '正值表示误差降低', color=lower, weight='bold', fontsize=12)
    fig.text(.80, .785, '负值表示误差升高', color=higher, weight='bold', fontsize=12)
    cmap = LinearSegmentedColormap.from_list('difference', [higher, ROSE, blend(GRID, 'white', .78), MINT, lower])
    norm = CenteredNorm(halfrange=abs(delta).max())
    ax.imshow(values.to_numpy(), aspect='auto', cmap=cmap, norm=norm, interpolation='nearest')
    ax.set_xticks(range(10), labels=[f'{d} 日' for d in values.columns])
    ax.set_yticks(range(3), labels=[f'{m} 月' for m in values.index])
    ax.tick_params(top=False, labeltop=True, labelbottom=False, length=0, pad=8)
    ax.spines[:].set_visible(False)
    for i, row in enumerate(values.to_numpy()):
        for j, v in enumerate(row):
            ax.add_patch(Rectangle((j-.5, i-.5), 1, 1, facecolor='none', edgecolor='white', lw=3))
            color = 'white' if abs(v) > .72 * norm.halfrange else INK
            ax.text(j, i, f'{v:+,.0f}', color=color, ha='center', va='center', fontsize=12, weight='bold')
    fig.text(.041, .097, f'2020 年三个开发窗口中，{(delta > 0).sum()} 天误差降低，{(delta < 0).sum()} 天误差升高。每格按当天 96 个点计算，逐日差值不能直接相加得到窗口 RMSE 的变化。', color=GRAY, fontsize=11.5)
    fig.savefig(destination / 'daily_changes.png', dpi=160)
    plt.close(fig)


def window_errors(scores, destination):
    matrix = scores.pivot(index='model_id', columns='window_id', values='RMSE').loc[scores.model_id.unique()]
    fig, axes = plt.subplots(1, 3, figsize=(14, 6.3), sharey=True)
    fig.subplots_adjust(left=.124, right=.97, top=.72, bottom=.14, wspace=.12)
    fig.text(.032, .90, '三个开发窗口的预测误差', size=21, weight='bold')
    fig.text(.033, .815, '各窗口使用相同横轴。条形越短，预测误差越小。', size=12, color=GRAY)
    for ax, window in zip(axes, matrix.columns):
        data = matrix[window]
        ax.barh(range(len(data)), data, height=.5, color=[LABELS[k][2] for k in data.index])
        ax.set_yticks(range(len(data)), labels=[LABELS[k][1] for k in data.index])
        ax.set_xlim(0, matrix.max().max() * 1.31)
        ax.set_title(f'2020 年 {int(window[-4:-2])} 月 1—10 日', fontsize=13, weight='bold')
        ax.set_xlabel('RMSE（kW）')
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='x', color=GRID)
        ax.xaxis.set_major_formatter(ticker.StrMethodFormatter('{x:,.0f}'))
        ax.tick_params(length=0)
        for i, value in enumerate(data):
            ax.text(value + 560, i, f'{value:,.0f}', va='center', fontsize=10.5,
                    weight='bold' if value == data.min() else 'normal')
    axes[0].invert_yaxis()
    fig.savefig(destination / 'window_rmse.png', dpi=150)
    plt.close(fig)


def forecast_plot(forecasts, destination):
    fig, axes = plt.subplots(3, 1, figsize=(15, 9.3), sharex=True, sharey=True)
    fig.subplots_adjust(left=.096, right=.97, top=.83, bottom=.088, hspace=.35)
    series = [('actual_load_kw', '实际负荷', INK, '-')]
    if 'catboost' in forecasts:
        series.append(('catboost', LABELS['catboost'][1], LABELS['catboost'][2], ':'))
    series.extend([('A2', '组合版', BLUE, '--'), ('B6', LABELS['B6'][1], ROSE, '-')])
    fig.text(.036, .937, '实际负荷与模型预测曲线', fontsize=22, weight='bold')
    fig.text(.037, .886, '每个窗口连续预测 10 天，每天 96 个点。横轴标注各日零点。', color=GRAY, size=12)
    for ax, (window, data) in zip(axes, forecasts.groupby('window_id')):
        for key, label, color, style in series:
            ax.plot(range(len(data)), data[key], color=color, ls=style, lw=1.45, label=label)
        ax.set_xlim(0, 959)
        ax.set_xticks(range(0, 960, 96), labels=[f'{d} 日' for d in range(1, 11)])
        ax.set_title(f'2020 年 {int(window[-4:-2])} 月', loc='left', fontsize=13, weight='bold')
        ax.set_ylabel('负荷（kW）')
        ax.yaxis.set_major_formatter(ticker.StrMethodFormatter('{x:,.0f}'))
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.grid(color=GRID, lw=.7)
    axes[0].legend(loc='lower right', bbox_to_anchor=(1, 1.09), frameon=False, ncol=len(series))
    fig.savefig(destination / 'forecast.png', dpi=150)
    plt.close(fig)


def extrema_plots(destination):
    """Compare daily extremes in separate development windows, with common row scales."""
    daily = pd.read_csv(destination / 'daily_extrema.csv', parse_dates=['date']).sort_values('date')
    ours = LABELS['B6'][2]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.1), sharey='row')
    fig.subplots_adjust(left=.10, right=.97, top=.765, bottom=.07, wspace=.10, hspace=.32)
    fig.suptitle('日最大、最小负荷的实测值与预测值', y=.966, fontsize=19, weight='bold')
    for i, key in enumerate(['max', 'min']):
        label = '日最大负荷' if i == 0 else '日最小负荷'
        axes[i, 0].set_ylabel(f'{label}（kW）', labelpad=8)
        for j, (month, group) in enumerate(daily.groupby(daily.date.dt.month)):
            ax = axes[i, j]
            if i == 0:
                ax.set_title(f'{month} 月 1—10 日', size=13, weight='bold', pad=11)
            days = group.date.dt.day
            ax.set_xticks(range(1, 11))
            ax.set_xlim(.4, 10.6)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=6, labelsize=10)
            ax.set_axisbelow(True)
            ax.grid(axis='y', color=GRID, lw=.9)
            ax.yaxis.set_major_formatter(ticker.StrMethodFormatter('{x:,.0f}'))
            ax.plot(days, group[f'actual_{key}_kw'], color=INK, lw=1.8, marker='o',
                    ms=5, mfc='white', mew=1.4, label='实测值')
            ax.plot(days, group[f'pred_{key}_kw'], color=ours, ls='--', lw=1.9,
                    marker='D', ms=4, label='EH-TiDE 预测值')
            ax.set_ylim((165000, 300000) if i == 0 else (-10000, 205000))
            ax.yaxis.set_major_locator(ticker.MultipleLocator(30000 if i == 0 else 50000))
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper center', ncol=2,
               bbox_to_anchor=(.5, .912), frameon=False, fontsize=11.5)
    fig.savefig(destination / 'daily_extrema.png', dpi=160)
    plt.close(fig)
    timing_comparison(pd.read_csv(destination / 'summary.csv', index_col='model_id'), destination)


def timing_comparison(summary, destination):
    models = [name for name in LABELS if name in summary.index]
    colors = [LABELS[name][2] for name in models]
    names = ['TiDE ' + LABELS[name][1] if name not in ('B6', 'catboost')
             else LABELS[name][1] for name in models]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.8), sharey=True, sharex=True)
    fig.subplots_adjust(left=.168, right=.97, bottom=.10, top=.79, wspace=.095)
    fig.suptitle('峰谷时刻平均绝对误差（分钟）', y=.949, size=19, weight='bold')
    for ax, key, title in zip(axes, ('peak_time_MAE_min', 'valley_time_MAE_min'), ('峰值时刻', '谷值时刻')):
        values = summary.loc[models, key]
        bars = ax.barh(range(len(models)), values, height=.51, color=colors)
        ax.set_yticks(range(len(models)), labels=names)
        ax.set_title(title, size=13, weight='bold', pad=10)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.grid(axis='x', color=GRID, lw=.8)
        ax.tick_params(length=0, pad=8)
        ax.xaxis.set_major_locator(ticker.MultipleLocator(50))
        ax.margins(x=.19, y=.065)
        for bar, value in zip(bars, values):
            ax.annotate(f'{value:g}', (value, bar.get_y() + bar.get_height()/2),
                        xytext=(6, 0), textcoords='offset points', va='center', color=INK,
                        fontsize=11.5, weight='bold' if value == values.min() else 'normal')
    axes[0].invert_yaxis()
    fig.savefig(destination / 'peak_valley_time_error.png', dpi=160)
    plt.close(fig)


def plot_style():
    fonts = ['Microsoft YaHei', 'PingFang SC', 'Noto Sans CJK SC', 'Source Han Sans SC', 'SimHei']
    available = {font.name for font in font_manager.fontManager.ttflist}
    font = next((name for name in fonts if name in available), None)
    if font is None:
        raise RuntimeError('Install a Chinese font such as Noto Sans CJK SC to render the figures')
    return plt.rc_context({'font.family': font, 'text.color': INK, 'axes.labelcolor': GRAY,
                         'xtick.color': GRAY, 'ytick.color': GRAY, 'font.size': 11})


def render(means, curves, scores, forecasts, destination):
    with plot_style():
        table(means, destination)
        learning_curves(curves, destination)
        window_errors(scores, destination)
        daily_changes(pd.read_csv(destination / 'daily_metrics.csv'), destination)
        extrema_plots(destination)
        forecast_plot(forecasts, destination / 'local')


if __name__ == '__main__':
    # Regenerate report figures from the shared CSVs without loading private predictions.
    folder = Path(__file__).resolve().parents[1] / 'experiments/round5'
    with plot_style():
        table(pd.read_csv(folder / 'summary.csv', index_col='model_id'), folder)
        learning_curves(pd.read_csv(folder / 'curves.csv', index_col='epoch'), folder)
        window_errors(pd.read_csv(folder / 'window_metrics.csv'), folder)
        daily_changes(pd.read_csv(folder / 'daily_metrics.csv'), folder)
        extrema_plots(folder)
