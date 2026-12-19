"""Verify saved forecasts for five TiDE variants and an optional original CatBoost baseline."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from baselines.deep.run import verify_marker
from baselines.features import target_index
from round5.report import METRICS
from round5.run import PLAN, ablation_variants
from src.validation_protocol import daily_extrema, evaluate_forecast, point_metrics, validate_score_population


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def checked_score(pred, origin, record):
    if not pred.index.equals(target_index(origin)):
        raise ValueError('Incorrect prediction grid')
    score, _ = evaluate_forecast(pred.actual_load_kw, pred.predicted_load_kw)
    if score['valid_points'] != 960 or score['truth_signature'] != record['score']['truth_signature']:
        raise ValueError('Unexpected evaluation population')
    np.testing.assert_allclose([score[k] for k in METRICS],
                               [record['score'][k] for k in METRICS], rtol=1e-10)
    return score


def read_catboost(root, window):
    # Accept either Round 4's sealed output or its pooled reproduction.
    folder = root / 'catboost'
    origin = pd.to_datetime(window.split('_')[-1], format='%Y%m%d')
    if (folder / f'metrics_{window}.json').exists():
        prefix = f'730d_{window}_300'
        record = load(folder / f'metrics_{window}.json')
        table = pd.read_csv(root / 'predictions.csv', parse_dates=['timestamp'],
                            float_precision='round_trip', usecols=['window_id', 'timestamp', 'actual_kw', 'catboost'])
        pred = table.loc[table.window_id == window, ['timestamp', 'actual_kw', 'catboost']].set_index('timestamp')
        pred.columns = ['actual_load_kw', 'predicted_load_kw']
    else:
        from baselines.deep.controlled_report import valid_marker
        prefix = f'730d_{window}_{root.name}'
        if not valid_marker(folder, prefix):
            raise ValueError(f'Invalid CatBoost artifacts for {window}')
        record = load(folder / f'metrics_{prefix}.json')
        pred = pd.read_csv(folder / f'prediction_{prefix}.csv', parse_dates=['timestamp'],
                           float_precision='round_trip').set_index('timestamp')
    fit = record['fit']
    params = load(Path(__file__).resolve().parents[1] / 'baselines/config_cpu_compare_300.json')['models']['catboost']
    if (fit['model_id'] != 'catboost' or fit['parameters'] != params or fit['smoke'] or fit['early_stopping']
            or fit['seed'] != PLAN['seed'] or fit['actual_iterations'] != PLAN['epochs']
            or fit['history_days'] != 730 or fit['loss_kind'] != 'raw_output_rmse_kw'
            or len(fit['features']) != 27 or any('holiday' in key for key in fit['features'])
            or pd.Timestamp(fit['training_start']) != origin - pd.Timedelta(days=730)
            or pd.Timestamp(fit['training_end']) >= origin or (pred.predicted_load_kw < 0).any()):
        raise ValueError(f'Expected original 730-day CatBoost for {window}')
    score = checked_score(pred, origin, record)
    curve = pd.read_csv(folder / f'loss_{prefix}.csv')
    # The tree logger scores raw predictions. Only the final forecast is clipped.
    if (curve.iteration.tolist() != list(range(1, PLAN['epochs'] + 1))
            or not np.isfinite(curve.development_rmse_kw).all()
            or curve.development_rmse_kw.iloc[-1] + 1e-2 < score['RMSE']):
        raise ValueError('Invalid CatBoost development curve')
    row = dict(model_id='catboost', window_id=window, history_days=730, context_days=None,
               training_points=fit['training_points'], **score)
    return row, curve.development_rmse_kw.to_numpy(), pred


def read_window(folder, name, window, *, seed=PLAN['seed']):
    old = (name in ('tide2_plain', 'tide2_event')
           and (folder / f'success_730d_{window}_300.json').exists())
    prefix = f'730d_{window}_300' if old else window
    if not verify_marker(folder, prefix):
        raise ValueError(f'Invalid or incomplete artifacts for {name} {window}')
    record = load(folder / f'metrics_{prefix}.json')
    fit = record['fit']
    if (fit['model_id'] != name or fit['window_id'] != window or fit['smoke']
            or fit['seed'] != seed or fit['epochs'] != PLAN['epochs']
            or fit['early_stopping'] or not fit['reload_verified']):
        raise ValueError(f'Invalid training settings for {name} {window}')
    if old:
        spec = fit['spec']
        if name == 'tide2_plain' and spec.get('family') != 'TiDE':
            raise ValueError('Expected plain TiDE')
        if name == 'tide2_event' and not spec.get('event'):
            raise ValueError('Expected the dedicated event branch')
        days = fit['history_days']
    else:
        # Early A2 results store their configuration only in the batch settings.
        spec = load(folder.parent / 'settings.json')['variants'][name]
        expected = ablation_variants()[name]
        if (spec != expected or fit.get('spec', spec) != spec
                or fit['training']['context_days'] != 14):
            raise ValueError(f'Unexpected model specification for {name}')
        days = fit['training']['history_days']
    origin = pd.to_datetime(window.split('_')[-1], format='%Y%m%d')
    samples = fit['samples']
    if (days != samples['sample_origins'] or pd.Timestamp(samples['cutoff']) != origin
            or pd.Timestamp(samples['training_start']) != origin - pd.Timedelta(days=days)
            or pd.Timestamp(samples['training_end']) >= origin):
        raise ValueError(f'Training labels differ for {name} {window}')
    pred = pd.read_csv(folder / f'prediction_{prefix}.csv', parse_dates=['timestamp'],
                       float_precision='round_trip').set_index('timestamp')
    score = checked_score(pred, origin, record)
    curve = pd.read_csv(folder / f'loss_{prefix}.csv')
    if (curve.epoch.tolist() != list(range(1, PLAN['epochs'] + 1))
            or not np.isfinite(curve.outer_RMSE_kw).all()):
        raise ValueError('Invalid training curve')
    np.testing.assert_allclose(curve.outer_RMSE_kw.iloc[-1], score['RMSE'], rtol=1e-10)
    row = dict(model_id=name, window_id=window, history_days=days, context_days=14,
               training_points=samples['unique_target_labels'], **score)
    return row, curve.outer_RMSE_kw.to_numpy(), pred


def collect(baseline, holiday, combined, final, trees=None):
    roots = {'tide2_plain': baseline, 'tide2_event': baseline, 'tide2_holiday': holiday,
             'A2': combined, 'B6': final}
    configs = [load(root / 'settings.json') for root in dict.fromkeys(roots.values())]
    for cfg in configs:
        if (cfg['smoke'] or any(cfg[k] != PLAN[k] for k in ('seed', 'epochs', 'threads', 'windows'))
                or any(cfg[k] != configs[0][k] for k in ('optimizer', 'architecture', 'audit_run', 'protocol_run'))):
            raise ValueError('Use matched full-length batches from the same data and protocol')
    if 'training' in configs[0] and configs[0]['training']['context_days'] != 14:
        raise ValueError('Baseline needs 14-day inputs')
    if trees:
        roots = {'catboost': trees, **roots}
    rows, curves, predictions, daily = [], {}, {}, []
    for name, root in roots.items():
        values = []
        for window in PLAN['windows']:
            if name == 'catboost':
                record, curve, pred = read_catboost(root, window)
            else:
                record, curve, pred = read_window(root / name, name, window)
            rows.append(record)
            values.append(curve)
            if window not in predictions:
                predictions[window] = pred[['actual_load_kw']].copy()
            pd.testing.assert_series_equal(predictions[window].actual_load_kw, pred.actual_load_kw)
            predictions[window][name] = pred.predicted_load_kw
            for day, group in pred.groupby(pred.index.normalize()):
                metrics = point_metrics(group.actual_load_kw, group.predicted_load_kw)
                daily.append(dict(model_id=name, window_id=window, date=day.date(),
                                  **{k: metrics[k] for k in METRICS[:4] + ['valid_points', 'MAPE_points']}))
        curves[name] = np.mean(values, axis=0)
    scores = pd.DataFrame(rows)
    scores['context_days'] = scores.context_days.astype('Int64')
    validate_score_population(scores, PLAN['windows'])
    for _, group in scores.groupby('window_id'):
        short = group[~group.model_id.isin(['A2', 'B6'])]
        full = group[group.model_id.isin(['A2', 'B6'])]
        if (not short.history_days.eq(730).all() or short.training_points.nunique() != 1
                or full.history_days.nunique() != 1 or full.training_points.nunique() != 1
                or full.history_days.min() <= 730):
            raise ValueError('Mismatched training data within a contrast')
    means = scores.groupby('model_id', sort=False)[METRICS].mean()
    means['worst_RMSE'] = scores.groupby('model_id').RMSE.max()
    means['seed'], means['epochs'] = PLAN['seed'], PLAN['epochs']
    curves = pd.DataFrame(curves, index=pd.RangeIndex(1, PLAN['epochs'] + 1, name='epoch'))
    fields = ['model_id', 'window_id', 'history_days', 'context_days', 'training_points', 'valid_points']
    forecasts = pd.concat(predictions, names=['window_id', 'timestamp']).reset_index()
    return means, scores[fields + METRICS], curves, pd.DataFrame(daily), forecasts


def contrasts(scores):
    """Compare one change at a time within the same training history."""
    pairs = [('tide2_plain', 'tide2_event'), ('tide2_plain', 'tide2_holiday'), ('A2', 'B6')]
    rows = []
    for baseline, candidate in pairs:
        pair = scores[scores.model_id.isin([baseline, candidate])]
        for window, group in [*pair.groupby('window_id'), ('mean', pair)]:
            values = group.groupby('model_id')[METRICS].mean()
            before, after = values.loc[baseline], values.loc[candidate]
            rows.append(dict(baseline=baseline, candidate=candidate, window_id=window,
                             RMSE_reduction_pct=100 * (1 - after.RMSE / before.RMSE),
                             **{f'{k}_reduction': before[k] - after[k] for k in METRICS}))
    return pd.DataFrame(rows)


def export_extrema(forecasts, scores, destination):
    """Export the final model's daily aggregates without the underlying load series."""
    days = []
    for window in PLAN['windows']:
        frame = forecasts[forecasts.window_id == window].set_index('timestamp').sort_index()
        origin = pd.to_datetime(window.split('_')[-1], format='%Y%m%d')
        if not frame.index.equals(target_index(origin)) or not np.isfinite(frame[['actual_load_kw', 'B6']]).all().all():
            raise ValueError(f'Incomplete load series for {window}')
        daily = daily_extrema(frame.actual_load_kw, frame.B6)
        expected = scores[(scores.model_id == 'B6') & (scores.window_id == window)].iloc[0]
        np.testing.assert_allclose(
            daily[['max_abs_error_kw', 'min_abs_error_kw', 'max_time_error_min', 'min_time_error_min']].mean(),
            [expected.daily_max_MAE_kw, expected.daily_min_MAE_kw,
             expected.peak_time_MAE_min, expected.valley_time_MAE_min], atol=1e-7, rtol=0)
        days.append(daily.assign(window_id=window, seed=PLAN['seed'], model_id='B6'))
    pd.concat(days).to_csv(destination / 'daily_extrema.csv', index=False, float_format='%.8f',
                           date_format='%Y-%m-%d', lineterminator='\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=Path, help='One complete --ablation run')
    for arg in ('baseline', 'holiday', 'combined', 'final'):
        parser.add_argument('--' + arg, type=Path)
    parser.add_argument('--trees', type=Path, help='Round 4 batch containing the original 730-day CatBoost')
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--csv-only', action='store_true', help='Skip Chinese plots on servers without CJK fonts')
    args = parser.parse_args()
    sources = [args.baseline, args.holiday, args.combined, args.final]
    if args.batch and not any(sources):
        sources = [args.batch] * 4
    elif args.batch or not all(sources):
        parser.error('Use --batch or supply all four source directories')
    means, scores, curves, daily, forecasts = collect(*sources, trees=args.trees)
    args.destination.mkdir(parents=True, exist_ok=False)
    export_extrema(forecasts, scores, args.destination)
    means.to_csv(args.destination / 'summary.csv', float_format='%.8f')
    scores.to_csv(args.destination / 'window_metrics.csv', index=False, float_format='%.8f')
    curves.to_csv(args.destination / 'curves.csv', float_format='%.8f')
    daily.to_csv(args.destination / 'daily_metrics.csv', index=False, float_format='%.8f')
    contrasts(scores).to_csv(args.destination / 'paired.csv', index=False, float_format='%.8f')
    local = args.destination / 'local'
    local.mkdir()
    forecasts.to_csv(local / 'predictions.csv', index=False)
    if not args.csv_only:
        from round5.ablation_plots import render
        render(means, curves, scores, forecasts, args.destination)
    print(means.to_string())


if __name__ == '__main__':
    main()
