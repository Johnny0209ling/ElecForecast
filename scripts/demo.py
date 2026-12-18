"""Run a deterministic forecasting demo using generated inputs and the real data pipeline."""
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from baselines.features import BaselineData
from baselines.models import predict_baseline
from baselines.run import load_inputs
from src import data_audit, validation_protocol

ROOT = Path(__file__).resolve().parents[1]
HISTORY_START = pd.Timestamp('2020-01-01')
FORECAST_START = pd.Timestamp('2020-08-01')
DEVELOPMENT_START = pd.Timestamp('2020-06-01')
CONFIRMATION_START = pd.Timestamp('2020-07-01')


def write_config(path, values):
    path.write_text(json.dumps(values, ensure_ascii=False, indent=2), encoding='utf-8')
    return path


def generate_inputs(folder, config):
    rng = np.random.default_rng(42)
    for part, start, end in [('train', HISTORY_START, FORECAST_START),
                             ('test', FORECAST_START, FORECAST_START + pd.Timedelta(days=10))]:
        dates = pd.date_range(start, end, freq='D', inclusive='left')
        times = pd.date_range(start, end, freq='15min', inclusive='left')
        load, weather, orders = [folder / config['files'][part+'_'+kind] for kind in ('load','weather','orders')]
        load.parent.mkdir(parents=True, exist_ok=True)
        temp = 20 + 7 * np.sin(2*np.pi*(dates.dayofyear.to_numpy()-100)/366)
        weather_rows = zip(dates.strftime('%Y-%m-%d'),
                           np.where(dates.dayofweek < 5, '晴', '多云'), temp+6, temp-4,
                           ['微风']*len(dates), ['微风']*len(dates))
        pd.DataFrame(weather_rows, columns=data_audit.SCHEMAS['weather']).to_csv(
            weather, index=False, encoding=config['encoding'], float_format='%.2f')
        event_times = dates[::9] + pd.Timedelta(hours=6, minutes=30)
        orders.write_text(''.join(f'时间：{t}，开关状态：半开\n' for t in event_times),
                          encoding=config['encoding'])
        values = np.full(len(times), np.nan)
        if part == 'train':
            phase = (times.hour.to_numpy()*60+times.minute.to_numpy()) / 1440
            weekend = np.where(times.dayofweek < 5, 0, 9000)
            values = (75000 - 18000*np.cos(2*np.pi*(phase-.13)) - weekend
                      + np.repeat(np.maximum(temp-20,0),96)*2200 + rng.normal(0,1100,len(times)))
            values[times.isin(event_times)] *= .5
        pd.DataFrame({data_audit.SCHEMAS['load'][0]:times,data_audit.SCHEMAS['load'][1]:values}).to_csv(
            load,index=False,encoding=config['encoding'],float_format='%.2f')


def main():
    work = ROOT/'outputs'/'demo'/uuid4().hex[:12]
    configs = work/'configs'
    configs.mkdir(parents=True)
    audit_config = json.loads((ROOT/'configs'/'data_audit.json').read_text(encoding='utf-8'))
    audit_config.update(data_root='synthetic_data', output_root='audit', cache_root='cache',
                        train_start=str(HISTORY_START), train_end=str(FORECAST_START-pd.Timedelta(minutes=15)),
                        forecast_start=str(FORECAST_START))
    audit_config['files'] = {f'{part}_{kind}': f'{part}/{kind}.{extension}'
                             for part in ('train','test')
                             for kind, extension in [('load','csv'),('weather','csv'),('orders','txt')]}
    generate_inputs(work/audit_config['data_root'], audit_config)
    audit = data_audit.run(write_config(configs/'audit.json',audit_config))

    protocol = json.loads((ROOT/'configs'/'validation_protocol.json').read_text(encoding='utf-8'))
    (configs/'project_assumptions.json').write_bytes((ROOT/'configs'/'project_assumptions.json').read_bytes())
    protocol.update(audit_run=audit.relative_to(work).as_posix(),output_root='protocol',
                    minimum_history_days=60, confirmation_origins=[CONFIRMATION_START.strftime('%Y-%m-%d')],
                    final_origin=FORECAST_START.strftime('%Y-%m-%d'),
                    development_origins=dict(start=DEVELOPMENT_START.strftime('%Y-%m-%d'),
                                             end=DEVELOPMENT_START.strftime('%Y-%m-%d'),frequency='MS'))
    protocol_run = validation_protocol.run(write_config(configs/'validation.json',protocol))
    frame, windows, _, verify = load_inputs(work,dict(protocol_run=protocol_run.relative_to(work)))
    data = BaselineData(frame,dict(warmup_days=28,history_days=120,origin_stride_days=10))
    results = work/'forecasts'
    results.mkdir()
    scores=[]
    for check in windows.loc[windows.role.isin(['development','final'])].itertuples():
        for model in ('seasonal_week','ridge'):
            pred, _ = predict_baseline(model,data,check.origin,seed=42,threads=1)
            actual = frame.load_kw.reindex(pred.index)
            score, extrema = validation_protocol.evaluate_forecast(actual,pred)
            stem=f'{check.role}_{model}'
            data_audit.save_csv(pd.DataFrame({'timestamp':pred.index,'actual_load_kw':actual.to_numpy(),
                                              'predicted_load_kw':pred.to_numpy()}),results/f'{stem}_prediction.csv')
            data_audit.save_csv(extrema,results/f'{stem}_extrema.csv')
            scores.append(dict(model=model,role=check.role,**score))
    verify()
    data_audit.save_csv(pd.DataFrame(scores),results/'demo_scores.csv')
    print(results)


if __name__ == '__main__':
    main()
