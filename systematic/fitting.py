"""Training-only scaling, matched point rows, and fixed final-epoch scoring."""
import csv
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from baselines.cpu_logging import write_json, plot_forecast
from baselines.deep.data import DeepData
from baselines.deep.run import seal
from baselines.deep.train import set_seed
from baselines.features import BaselineData
from src.data_audit import save_csv
from src.validation_protocol import evaluate_forecast, point_metrics
from .networks import network


def tensor(x):
    return torch.tensor(np.asarray(x), dtype=torch.float32)


def samples(frame, origin, spec, days, settings):
    if spec['family'] == 'MLP':
        data = BaselineData(frame, dict(settings['tree_training'], history_days=days))
        features, labels = data.training_data(origin)
        columns = features.columns[:spec['features']]
        if len(features.columns) != 27 or columns[18] != 'has_order':
            raise ValueError('Unexpected tree feature schema')
        train = features[columns]
        future = data.features(origin)[columns]
        scale = train.std(ddof=0)
        scale = scale.where(scale > 1e-6, 1.)
        mean, center, spread = train.mean(), float(labels.mean()), max(1., float(labels.std(ddof=0)))
        transform = dict(target_mean=center, target_scale=spread, columns=columns.tolist(),
                         mean=mean.tolist(), scale=scale.tolist(), cutoff=str(origin))
        x = tensor((train - mean) / scale)
        y = tensor((labels - center) / spread).reshape(-1, 1)
        dataset = TensorDataset(x, y, torch.ones_like(y))
        outer = (tensor((future - mean) / scale),)
        meta = dict(first_label=str(labels.index.min()), last_label=str(labels.index.max()),
                    unique_target_labels=labels.index.nunique(), samples=len(labels), input_columns=columns.tolist())
    else:
        data = DeepData(frame, dict(settings['training'], history_days=days))
        windows = data.dataset(origin)
        transform = windows.transform.save_dict()
        outer = tuple(tensor(x).unsqueeze(0) for x in data.inputs(origin, windows.transform))
        # WindowDataset assigns zero weight to every unavailable target and
        # inverse coverage to each observed label. All networks use point MSE.
        parts = (0, 1, 2, 3, 4, 6)
        dataset = TensorDataset(*(torch.stack([row[i] for row in windows]) for i in parts))
        meta = dict(windows.metadata, samples=len(windows))
    if not all(torch.isfinite(x).all() for x in (*dataset.tensors, *outer)):
        raise ValueError('Nonfinite training or inference tensor')
    return dataset, outer, transform, meta


def forecast(net, outer, transform):
    net.eval()
    with torch.no_grad():
        raw = net(*outer).reshape(-1).double().numpy()
    raw = raw * transform['target_scale'] + transform['target_mean']
    if raw.shape != (960,) or not np.isfinite(raw).all():
        raise ValueError('Invalid forecast')
    return raw


def sensitivity(net, spec, outer, transform):
    # Changes are measured at inference only. Standardized zero = historical mean.
    reference = forecast(net, outer, transform)
    result = {}
    column_axis = 0 if spec['family'] == 'MLP' else 2
    for name, block in [('weather', slice(9, 15)), ('orders', slice(15, 19)), ('calendar', slice(0, 9))]:
        altered = list(outer)
        modified = altered[column_axis].clone()
        modified[..., block] = 0.
        altered[column_axis] = modified
        result[name + '_mean_abs_change_kw'] = float(np.abs(forecast(net, altered, transform) - reference).mean())
    if spec['family'] == 'TiDE' and spec['projection'] == 2 and spec['norm']:
        with torch.no_grad():
            projection = net.projection
            z = projection.hidden(outer[2]) + projection.skip(outer[2])
            normalized = torch.nn.functional.layer_norm(z, (2,), eps=projection.norm.eps)
            result['projection_saturation_pct'] = float((normalized.abs() > .99).float().mean()) * 100
    return result


def train(frame, origin, window, name, days, spec, settings, folder, prefix, progress):
    start = time.perf_counter()
    seed, threads = settings['seed'], settings['threads']
    opts, epochs = settings['optimizer'], settings['epochs']
    dataset, outer, transform, meta = samples(frame, origin, spec, days, settings)
    point = spec['family'] == 'MLP'
    batch = settings['point_batch'] if point else opts['batch_size']
    if settings['smoke']:
        dataset = torch.utils.data.Subset(dataset, range(min(len(dataset), batch * 2)))
    loader = DataLoader(dataset, batch_size=batch, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    evaluation = DataLoader(dataset, batch_size=batch * 2)
    set_seed(seed, threads)
    net = network(spec, settings['architecture'])
    set_seed(seed, threads)
    optimizer = torch.optim.AdamW(net.parameters(), lr=opts['learning_rate'], weight_decay=opts['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=opts['minimum_learning_rate'])
    index = pd.date_range(origin, periods=960, freq='15min', name='timestamp')
    truth = frame.load_kw.reindex(index)
    keep = truth.notna().to_numpy()
    observed = truth.to_numpy()
    info = dict(model_id=name, window_id=window, history_days=days, spec=spec, seed=seed,
                epochs=epochs, batch_size=batch, parameters=sum(p.numel() for p in net.parameters()),
                samples=meta, transform=transform, optimizer=opts, early_stopping=False,
                weights_saved=bool(spec.get('candidate')), smoke=settings['smoke'])
    count = 0
    with (folder / f'fit_{prefix}.log').open('w', encoding='utf-8', buffering=1) as log, (
        folder / f'loss_{prefix}.csv').open('w', encoding='utf-8-sig', newline='') as file:
        for epoch in range(1, epochs + 1):
            net.train()
            lr = optimizer.param_groups[0]['lr']
            for *inputs, target, weight in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = ((net(*inputs) - target).square() * weight).sum() / weight.sum()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), opts['gradient_clip'], error_if_nonfinite=True)
                optimizer.step()
                count += 1
            scheduler.step()
            raw = forecast(net, outer, transform)
            pred = np.maximum(raw, 0.)
            metrics = point_metrics(observed, pred)
            total = denom = 0.
            with torch.no_grad():
                for *inputs, target, weight in evaluation:
                    total += ((net(*inputs) - target).square() * weight).sum().item()
                    denom += weight.sum().item()
            row = dict(epoch=epoch, learning_rate=lr, train_total_loss=total/denom,
                       train_point_RMSE_kw=np.sqrt(total/denom)*transform['target_scale'],
                       outer_raw_RMSE_kw=np.sqrt(((raw[keep]-observed[keep])**2).mean()),
                       outer_RMSE_kw=metrics['RMSE'], outer_WAPE_pct=metrics['WAPE_pct'],
                       outer_MAE_kw=metrics['MAE'], optimizer_steps=count, elapsed_seconds=time.perf_counter()-start)
            if epoch == 1:
                writer = csv.DictWriter(file, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            file.flush()
            if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
                print(f'{name} {window} days={days} {row}', file=log)
            progress(epoch)
    info.update(seconds=time.perf_counter()-start, steps=count, sensitivity=sensitivity(net, spec, outer, transform))
    if info['weights_saved']:
        artifact = folder / f'model_{prefix}.pt'
        torch.save(dict(state_dict=net.state_dict(), architecture=settings['architecture'], metadata=info,
                        optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict()), artifact)
        restored = torch.load(artifact, map_location='cpu', weights_only=True)
        other = network(restored['metadata']['spec'], restored['architecture'])
        other.load_state_dict(restored['state_dict'])
        np.testing.assert_array_equal(raw, forecast(other, outer, restored['metadata']['transform']))
        info['reload_verified'] = True
    series = pd.Series(pred, index=index)
    score, daily = evaluate_forecast(truth, series)
    score.update(model_id=name, window_id=window, seconds=info['seconds'])
    save_csv(pd.DataFrame(dict(timestamp=index, actual_load_kw=observed, predicted_load_kw=pred)), folder/f'prediction_{prefix}.csv')
    save_csv(daily, folder/f'extrema_{prefix}.csv')
    write_json(folder/f'metrics_{prefix}.json', dict(score=score, fit=info))
    plot_forecast(truth, series, folder/f'forecast_{prefix}.png', f'{name} {days}d {window}')
    from matplotlib import pyplot as plt
    curve = pd.read_csv(folder/f'loss_{prefix}.csv')
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    curve.plot(x='epoch', y=['train_point_RMSE_kw','outer_RMSE_kw'], ax=axes[0], ylabel='RMSE (kW)')
    curve.plot(x='epoch', y='train_total_loss', ax=axes[1], ylabel='Standardized training MSE')
    fig.tight_layout()
    fig.savefig(folder/f'loss_{prefix}.png', dpi=125)
    plt.close(fig)
    seal(folder, prefix)
