"""Verify the three final TiDE runs and export only aggregate results to Git."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from round5.ablation import load, read_window
from round5.report import METRICS
from round5.run import PLAN, ROOT, selected_variants
from src.validation_protocol import validate_score_population

SEEDS = (42, 43, 44)


def collect(batches):
    if len(batches) != len(SEEDS):
        raise ValueError('Provide one batch per seed, ordered 42, 43, 44')
    reference = load(batches[0] / 'settings.json')
    rows = []
    for seed, batch in zip(SEEDS, batches):
        cfg = load(batch / 'settings.json')
        if (cfg['smoke'] or cfg['seed'] != seed or 'B6' not in cfg['jobs']
                or cfg['variants']['B6'] != selected_variants()['B6']
                or any(cfg[k] != PLAN[k] for k in ('epochs', 'threads', 'windows'))
                or any(cfg[k] != reference[k] for k in
                       ('architecture', 'optimizer', 'protocol_run', 'audit_run', 'torch_version'))):
            raise ValueError(f'Incompatible final model batch for seed {seed}')
        for window in PLAN['windows']:
            row, _, _ = read_window(batch / 'B6', 'B6', window, seed=seed)
            rows.append(dict(row, seed=seed, model_id=f'B6_{seed}'))
    scores = pd.DataFrame(rows)
    validate_score_population(scores, PLAN['windows'])
    fields = ['history_days', 'context_days', 'training_points', 'valid_points']
    if scores.groupby('window_id')[fields].nunique().ne(1).any().any():
        raise ValueError('Training or evaluation population differs by seed')
    return scores.assign(model_id='round5', source_seed=scores.seed, deterministic=False)


def tables(final, reference):
    """Match main_comparison by seed, window and truth before any averaging."""
    rows = pd.concat([reference, final[reference.columns]], ignore_index=True)
    models = set(reference.model_id) | {'round5'}
    if ('round5' in set(reference.model_id) or set(rows.seed) != set(SEEDS)
            or rows[METRICS].isna().any().any()):
        raise ValueError('Unexpected model, seed, or missing score')
    for _, group in rows.groupby('seed'):
        if set(group.model_id) != models:
            raise ValueError('Missing a model for this seed')
        validate_score_population(group, PLAN['windows'])
    per_seed = rows.groupby(['model_id', 'seed'])[METRICS].mean().reset_index()
    summary = per_seed.groupby('model_id')[METRICS].agg(['mean', 'std'])
    summary.columns = ['_'.join(column) for column in summary.columns]
    summary['worst_window_RMSE'] = rows.groupby('model_id').RMSE.max()
    summary = summary.sort_values(['RMSE_mean', 'WAPE_pct_mean'])
    errors = rows.pivot(index=['seed', 'window_id'], columns='model_id', values='RMSE')
    paired = []
    for model in reference.model_id.unique():
        delta = errors.round5 - errors[model]
        paired.append(dict(baseline=model, RMSE_reduction_pct=100 * (1 - errors.round5.mean() / errors[model].mean()),
                           paired_wins=int((delta < 0).sum()), paired_cases=len(delta),
                           mean_delta_RMSE=delta.mean()))
    return {'summary': summary.reset_index(), 'seed_metrics': per_seed,
            'window_metrics': rows, 'paired': pd.DataFrame(paired)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batches', type=Path, nargs=3)
    parser.add_argument('--destination', type=Path, required=True, help='Local verification directory')
    parser.add_argument('--report', type=Path, default=ROOT / 'experiments/round5/seeds')
    args = parser.parse_args()
    reference = pd.read_csv(ROOT / 'experiments/main_comparison/window_metrics.csv', float_precision='round_trip')
    results = tables(collect(args.batches), reference)
    args.destination.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.destination) as tmp:
        folder = Path(tmp)
        for name, table in results.items():
            table.to_csv(folder / f'{name}.csv', index=False, lineterminator='\n')
        args.report.mkdir(exist_ok=True)
        for file in folder.iterdir():
            (args.report / file.name).write_bytes(file.read_bytes())
    print(results['summary'].to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
