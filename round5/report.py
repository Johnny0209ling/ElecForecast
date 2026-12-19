"""Compare matching development windows at the final scheduled epoch."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from baselines.deep.run import verify_marker
from src.data_audit import save_csv
from src.validation_protocol import evaluate_forecast, validate_score_population

METRICS = ['RMSE', 'MAE', 'MAPE_pct', 'WAPE_pct', 'daily_max_MAE_kw',
           'daily_min_MAE_kw', 'peak_time_MAE_min', 'valley_time_MAE_min']


def summarize(out, cfg, jobs):
    rows, forecasts = [], []
    sources = {}
    if 'b_reference' in cfg:
        sources.update({name: Path(cfg['b_reference']) for name in ('R4', 'A2')})
    sources.update({name: out for name in jobs})
    for name, source in sources.items():
        folder = source / name
        for w in cfg['windows']:
            if not verify_marker(folder, w):
                raise ValueError(f'Incomplete artifacts for {name} {w}')
            record = json.loads((folder / f'metrics_{w}.json').read_text(encoding='utf8'))
            fit = record['fit']
            if not fit['reload_verified'] or fit['epochs'] != cfg['epochs']:
                raise ValueError('Checkpoint or training budget mismatch')
            pred = pd.read_csv(folder / f'prediction_{w}.csv', parse_dates=['timestamp'],
                               float_precision='round_trip').set_index('timestamp')
            score, _ = evaluate_forecast(pred.actual_load_kw, pred.predicted_load_kw)
            np.testing.assert_allclose([score[k] for k in METRICS],
                                       [record['score'][k] for k in METRICS], rtol=1e-10)
            if w == 'development_20201001':
                # Positive signed errors mean overprediction on Oct 1 and 2.
                error = (pred.predicted_load_kw - pred.actual_load_kw).iloc[:192]
                score['oct_1_2_bias_kw'] = error.mean()
                score['oct_1_2_RMSE_kw'] = np.sqrt(error.pow(2).mean())
            rows.append(dict(model_id=name, window_id=w, epochs=fit['epochs'],
                             smoke=cfg['smoke'], **fit['training'], **score))
            forecasts.append(pred.reset_index().assign(model_id=name, window_id=w))
    scores = pd.DataFrame(rows)
    validate_score_population(scores, cfg['windows'])
    means = aggregate_scores(scores, cfg)
    save_csv(scores, out / 'window_metrics.csv')
    save_csv(pd.concat(forecasts), out / 'predictions.csv')
    save_csv(means.reset_index(), out / 'summary.csv')
    print(means.to_string(), flush=True)


def aggregate_scores(scores, cfg):
    """Summarize completed models, including the R4-only stage of --selected."""
    means = scores.groupby('model_id', sort=False)[METRICS].mean()
    october = scores[scores.window_id == 'development_20201001'].set_index('model_id')
    for field in ['oct_1_2_bias_kw', 'oct_1_2_RMSE_kw']:
        means[field] = october[field]
    means['worst_RMSE'] = scores.groupby('model_id').RMSE.max()
    means['epochs'] = cfg['epochs']
    means['smoke'] = cfg['smoke']
    if not cfg['smoke'] and 'R4' in means.index:
        means['improvement_vs_R4_pct'] = 100 * (1 - means.RMSE / means.loc['R4', 'RMSE'])
        if 'b_reference' in cfg or (cfg.get('selected') and 'A2' in means.index):
            means['improvement_vs_A2_pct'] = 100 * (1 - means.RMSE / means.loc['A2', 'RMSE'])
    return means
