"""Verify a full Round 5 batch and export only aggregate metrics and plots."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from round5.run import PLAN, B_PLAN, ROOT, selected_variants
from round5.report import METRICS, summarize


def plot(scores, means, destination, reference='R4'):
    colors = ['#445362', '#087e83', '#d58137', '#6952a3', '#3a71a2']
    names = means.index.tolist()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout='constrained',
                             gridspec_kw={'width_ratios': [1, 1.4]})
    y = np.arange(len(names))
    values = means.RMSE.to_numpy()
    best = values.argmin()
    ax = axes[0]
    ax.barh(y, values, height=.56, color=[colors[1] if i == best else colors[0] if i == 0
                                         else '#a4b9c9' for i in y])
    for i, v in enumerate(values):
        ax.text(v + values.max()*.02, i, f'{v:,.0f}', va='center', fontsize=10)
    ax.set(yticks=y, yticklabels=names, xlim=(0, values.max()*1.25), xlabel='Mean RMSE (kW)')
    ax.invert_yaxis()
    ax.set_title('Three-window average', loc='left', weight='bold')
    ax = axes[1]
    table = scores.pivot(index='model_id', columns='window_id', values='RMSE').loc[names]
    diff = table.loc[reference] - table
    limit = max(abs(diff.to_numpy()).max(), 1) * 1.45
    ax.imshow(diff, cmap='BrBG', aspect='auto', vmin=-limit, vmax=limit)
    for i, row in enumerate(diff.to_numpy()):
        for j, value in enumerate(row):
            ax.text(j, i, f'{value:+,.0f}' if names[i] != reference else 'baseline', ha='center', va='center',
                    color='white' if abs(value) > limit*.53 else '#102330', fontsize=10)
    ax.set(xticks=[0,1,2], xticklabels=['Apr 1–10','Jul 1–10','Oct 1–10'], yticks=y,
           yticklabels=names, xlabel=f'Positive = lower error than {reference}')
    ax.set_title(f'RMSE reduction vs {reference} (kW)', loc='left', weight='bold')
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7)
    fig.suptitle('Round 5   /   TiDE     •     2020 development windows     •     Epoch 300',
                 x=.01, ha='left', fontsize=13, weight='bold')
    fig.savefig(destination / 'comparison.png', dpi=160, facecolor='white')
    plt.close(fig)


def plot_curves(curves, destination):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout='constrained')
    for (name, rows), color in zip(curves.groupby('model_id', sort=False),
                                   ['#495461', '#008277', '#b24c20', '#664ba1', '#1c6eb2', '#a42362']):
        for ax in axes:
            ax.plot(rows.epoch, rows['mean'], label=name, color=color, linewidth=1.5,
                    linestyle='--' if name in ('R4', 'A2') else '-')
    axes[0].set(title='All 300 epochs', ylabel='Mean development RMSE (kW)', xlim=(1, 300))
    tail = curves[curves.epoch >= 200]['mean']
    axes[1].set(title='Final 100 epochs', xlim=(201, 300),
                ylim=(tail.min()-100, tail.max()+100))
    for ax in axes:
        ax.set_xlabel('Epoch')
        ax.grid(axis='y', alpha=.22)
        ax.spines[['top', 'right']].set_visible(False)
    axes[1].legend(loc='center left', bbox_to_anchor=(1.01, .5), frameon=False)
    fig.suptitle('TiDE   /   Equal-weight mean across April, July and October 2020',
                 x=.01, ha='left', weight='bold')
    fig.savefig(destination / 'curves.png', dpi=160, facecolor='white')
    plt.close(fig)


def export(out, destination):
    cfg = json.loads((out / 'settings.json').read_text(encoding='utf8'))
    phase_b = 'b_reference' in cfg
    plan = dict(PLAN)
    if phase_b:
        plan['variants'] = {n: dict(PLAN['variants']['A2'], **s) for n, s in B_PLAN.items()}
    elif cfg.get('selected'):
        plan['variants'] = selected_variants()
    jobs = list(plan['variants'])
    if cfg['smoke'] or cfg['jobs'] != jobs or any(cfg[k] != v for k, v in plan.items()):
        raise ValueError('Expected a complete formal Round 5 plan')
    summarize(out, cfg, jobs)
    sources = {name: Path(cfg['b_reference']) for name in ('R4', 'A2')} if phase_b else {}
    sources.update({name: out for name in jobs})
    scores = pd.read_csv(out / 'window_metrics.csv')
    means = pd.read_csv(out / 'summary.csv', index_col='model_id')
    original = pd.read_csv(ROOT / 'experiments/holiday_calendar/window_metrics.csv')
    control = original.query("model == 'tide2_event' and variant == 'holiday'").set_index('window_id')
    actual = scores.query("model_id == 'R4'").set_index('window_id').loc[control.index]
    if not actual.truth_signature.equals(control.truth_signature) or not scores.valid_points.eq(960).all():
        raise ValueError('Reference population differs')
    np.testing.assert_allclose(actual[METRICS], control[METRICS], rtol=1e-8, atol=1e-8)
    curves = []
    for name, source in sources.items():
        for window in PLAN['windows']:
            curve = pd.read_csv(source / name / f'loss_{window}.csv')
            if curve.epoch.tolist() != list(range(1, 301)):
                raise ValueError(f'Incomplete curve: {name}, {window}')
            row = scores[(scores.model_id == name) & (scores.window_id == window)].iloc[0]
            np.testing.assert_allclose(curve.outer_RMSE_kw.iloc[-1], row.RMSE, rtol=1e-10)
            curves.append(curve.assign(model_id=name))
    destination.mkdir(parents=True, exist_ok=False)
    means.drop(columns=['smoke']).to_csv(destination / 'summary.csv', float_format='%.8f')
    scores[['model_id','window_id','history_days','context_days','valid_points'] + METRICS].to_csv(
        destination / 'window_metrics.csv', index=False, float_format='%.8f')
    averages = pd.concat(curves).groupby(['model_id', 'epoch'], sort=False).outer_RMSE_kw.agg(
        ['mean', 'std', 'count']).reset_index()
    averages.to_csv(destination / 'curves.csv', index=False, float_format='%.8f')
    plot(scores, means, destination, 'A2' if phase_b or cfg.get('selected') else 'R4')
    plot_curves(averages, destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('batch', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    export(args.batch, args.destination)
