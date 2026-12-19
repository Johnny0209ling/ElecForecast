"""Render the Round 5 comparison and learning curves from scored aggregates."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from round5.run import ablation_variants

INK = '#192C3C'
GRAY = '#486074'
# Long and short display names, and a consistent color for each model.
LABELS = {
    'catboost': ('原版 CatBoost（未加节假日）', 'CatBoost', '#C34D31'),
    'tide2_plain': ('TiDE 基础版', '基础版', '#906335'),
    'tide2_event': ('TiDE + 工单分支', '工单分支版', '#556F91'),
    'tide2_holiday': ('TiDE + 节假日', '节假日版', '#9951A0'),
    'A2': ('TiDE + 工单分支 + 节假日', '组合版', '#246BC0'),
    'B6': ('Ours（组合版 + 残差修正）', 'Ours', '#007569'),
}


def table(means, destination):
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
    ax.text(.032, .064, '组合版和 Ours 使用全部可用历史，其他模型使用 730 天历史。工单分支指独立网络，各模型均保留常规工单字段。',
            color=GRAY, fontsize=12.5)
    fig.savefig(destination / 'comparison.png', dpi=150)
    plt.close(fig)


def learning_curves(curves, destination):
    fig = plt.figure(figsize=(16, 7.5))
    fig.text(.037, .916, '模型在开发集上的误差曲线', size=22, weight='bold')
    fig.text(.038, .855, '三个开发窗口的平均 RMSE 越低越好。浅色区域对应右图放大的最后 100 轮，曲线未经平滑处理。',
             size=13, color=GRAY)
    tail = curves.iloc[-100:]
    lower, upper = tail.min().min() - 480, tail.max().max() + 540
    for zoom, bounds in enumerate([[.079, .207, .333, .49], [.492, .207, .32, .49]]):
        ax = fig.add_axes(bounds)
        ax.spines[:].set_visible(False)
        ax.grid(axis='y', color='#DFE7EA', lw=.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=7, labelsize=10)
        ax.set_title('最后 100 轮' if zoom else '全部 300 轮', loc='left', pad=17, fontsize=15, weight='bold')
        ax.set_xlabel('训练轮次', labelpad=10)
        ax.set_ylabel('平均 RMSE（kW）', labelpad=5)
        ax.yaxis.set_major_formatter(ticker.StrMethodFormatter('{x:,.0f}'))
        ax.set_xlim(201 if zoom else 1, 300)
        ax.set_xticks([201, 220, 240, 260, 280, 300] if zoom else [1, 50, 100, 150, 200, 250, 300])
        if zoom:
            ax.set_ylim(lower, upper)
            ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=6, integer=True))
        else:
            ax.axvspan(201, 300, color='#EFF5F7', zorder=-1)
        for key in curves.columns:
            color = LABELS[key][2]
            ax.plot(curves.index, curves[key], color=color, ls='--' if key == 'catboost' else '-', lw=2 if key == 'B6' else 1.35)
    fig.text(.834, .73, '第 300 轮', fontsize=12, weight='bold')
    edge = upper
    for key, value in curves.iloc[-1].sort_values(ascending=False).items():
        _, label, color = LABELS[key]
        y = min(edge - .10*(upper - lower), value)
        edge = y
        ax.scatter(300, value, color=color, s=26, clip_on=False, zorder=5)
        ax.plot([301, 306], [value, y], color=color, lw=.95, clip_on=False)
        ax.text(307, y, label, va='center', fontsize=11.3, color=color, weight='bold')
        ax.text(352, y, f'{value:,.0f}', va='center', ha='right', fontsize=11.5, color=color, weight='bold')
    fig.add_artist(Line2D([.038, .961], [.098, .098], transform=fig.transFigure, color='#D6E1E7', lw=1))
    note = ('虚线为 CatBoost 的原始预测误差，实线为 TiDE 的非负截断后误差。主表统一按非负截断后的第 300 轮预测评分。'
            if 'catboost' in curves else '各组均按非负截断后的第 300 轮预测评分。')
    fig.text(.038, .047, note, size=11.6, color=GRAY)
    fig.savefig(destination / 'curves.png', dpi=150)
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
        ax.grid(axis='x', color='#E2E9ED')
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
        series.append(('catboost', '原版 CatBoost', LABELS['catboost'][2], ':'))
    series.extend([('A2', '组合版', '#3978C2', '--'), ('B6', 'Ours', '#00856D', '-')])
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
        ax.grid(color='#DFE7EA', lw=.7)
    axes[0].legend(loc='lower right', bbox_to_anchor=(1, 1.09), frameon=False, ncol=len(series))
    fig.savefig(destination / 'forecast.png', dpi=150)
    plt.close(fig)


def render(means, curves, scores, forecasts, destination):
    fonts = ['Microsoft YaHei', 'PingFang SC', 'Noto Sans CJK SC', 'Source Han Sans SC', 'SimHei']
    available = {font.name for font in font_manager.fontManager.ttflist}
    font = next((name for name in fonts if name in available), None)
    if font is None:
        raise RuntimeError('Install a Chinese font such as Noto Sans CJK SC to render the figures')
    with plt.rc_context({'font.family': font, 'text.color': INK, 'axes.labelcolor': GRAY,
                         'xtick.color': GRAY, 'ytick.color': GRAY, 'font.size': 11}):
        table(means, destination)
        learning_curves(curves, destination)
        window_errors(scores, destination)
        forecast_plot(forecasts, destination / 'local')
