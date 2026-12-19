"""Preview two timing-error charts with python -m round5.timing_plots."""
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Wedge

from round5.ablation_plots import GRAY, GRID, INK, LABELS, blend, plot_style, plt

FIELDS = ['peak_time_MAE_min', 'valley_time_MAE_min']
TITLE = '峰谷时刻平均绝对误差（分钟）'


def dumbbell(data, folder):
    peak, valley = LABELS['A2'][2], LABELS['B6'][2]
    fig, ax = plt.subplots(figsize=(10.8, 6.1))
    fig.subplots_adjust(left=.16, right=.956, top=.794, bottom=.10)
    fig.suptitle(TITLE, y=.96, size=19, weight='bold')
    handles = [Line2D([], [], color=c, marker='o', ls='', ms=9, label=name)
               for c, name in [(valley, '谷值时刻'), (peak, '峰值时刻')]]
    fig.legend(handles=handles, ncol=2, loc='upper center', bbox_to_anchor=(.5, .899),
               frameon=False, handletextpad=.35)
    ax.set_xlim(-4, 266)
    ax.set_xticks(range(0, 251, 50))
    ax.set_ylim(len(data)-.5, -.5)
    ax.set_yticks(range(len(data)), [LABELS[k][1] for k in data.index])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=10, colors=GRAY)
    ax.grid(color=GRID, lw=.8)
    ax.set_axisbelow(True)
    gradient = .68 * np.linspace(to_rgb(valley), to_rgb(peak), 100) + .32
    for y, (name, (hi, lo)) in enumerate(data.iterrows()):
        if name == 'B6':
            ax.axhspan(y-.46, y+.46, color=blend(valley, 'white', .87), zorder=-2)
            ax.get_yticklabels()[y].set(weight='bold', color=INK)
        x = np.linspace(lo, hi, 101)
        points = np.column_stack((x, np.full_like(x, y)))
        ax.add_collection(LineCollection(np.stack((points[:-1], points[1:]), axis=1),
                                         colors=gradient, lw=2, capstyle='round'))
        for value, color, offset, align in [(lo, valley, -11, 'right'), (hi, peak, 11, 'left')]:
            ax.scatter(value, y, s=158, color=color, alpha=.14, linewidths=0, zorder=3)
            ax.scatter(value, y, s=75, color=color, edgecolor='white', lw=1, zorder=4)
            ax.annotate(f'{value:g}', (value, y), xytext=(offset, 0), textcoords='offset points',
                        va='center', ha=align, weight='bold', fontsize=11, color=blend(color, INK, .55))
    fig.savefig(folder / 'peak_valley_dumbbell.png', dpi=180)
    plt.close(fig)


def radial(data, folder):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.45))
    fig.subplots_adjust(left=.026, right=.974, top=.847, bottom=.036, wspace=.09)
    fig.suptitle(TITLE, y=.952, size=19, weight='bold')
    limit = 50 * np.ceil(data.max().max() / 50)
    width = .102
    for ax, field, title in zip(axes, FIELDS, ['峰值时刻', '谷值时刻']):
        ax.set(aspect='equal', xlim=(-1.02, 1.02), ylim=(-1.02, 1.02))
        ax.set_axis_off()
        for i, (name, value) in enumerate(data[field].items()):
            _, label, color = LABELS[name]
            radius = 1 - i * .12
            # A common 270-degree scale, with an open quadrant for the labels.
            for size, fill in [(limit, blend(GRID, 'white', .54)), (value, color)]:
                ax.add_patch(Wedge((0, 0), radius, 90 - 270 * size / limit, 90,
                                   width=width, facecolor=fill, edgecolor='none'))
            y = radius - width / 2
            ax.text(-.294, y, label, va='center', ha='right', fontsize=11.8, color=INK)
            ax.text(-.042, y, f'{value:g}', va='center', ha='right',
                    fontsize=12, color=blend(color, INK, .48), weight='bold')
        ax.text(0, 0, title, ha='center', va='center', color=INK, weight='bold', fontsize=14)
    fig.savefig(folder / 'peak_valley_radial.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    data = pd.read_csv(root / 'experiments/round5/summary.csv', index_col='model_id').loc[list(LABELS), FIELDS]
    folder = root / 'outputs/round5/timing_previews'
    folder.mkdir(parents=True, exist_ok=True)
    with plot_style():
        dumbbell(data, folder)
        radial(data, folder)
