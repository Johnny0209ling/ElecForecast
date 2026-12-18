"""Use the original tree implementations, v3 TCN and a matched TiDE 2x2 experiment."""
import csv
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from baselines.cpu_logging import FitLog, plot_fit, plot_forecast, write_json
from baselines.cpu_models import train_logged
from baselines.features import BaselineData, target_index
from baselines.deep.data import DeepData
from baselines.deep.models import EventExtremaTiDE, loss_terms
from baselines.deep.train import set_seed, plot_loss
from baselines.deep.run import seal
from systematic.networks import network
from systematic.fitting import forecast, tensor, train as v3_train
from src.data_audit import save_csv
from src.validation_protocol import point_metrics, evaluate_forecast


def make_tide(architecture, variant):
    if variant['event']:
        model = EventExtremaTiDE(1344, 20, architecture)
        model.backbone.projection.norm = torch.nn.Identity()
        return model
    return network(dict(family='TiDE', projection=2, norm=False), architecture)


def labels(frame, origin):
    return frame.loc[(frame.index >= origin-pd.Timedelta(days=730)) &
                     (frame.index < origin), 'load_kw'].dropna()


def tree_data(frame, origin, settings):
    # Align the 10-day lattice to the cutoff, not the beginning of the file.
    cfg = dict(settings['tree_training'], history_days=730)
    first = origin - pd.Timedelta(days=730)
    gap = (first-frame.index.min()).days - cfg['warmup_days']
    if gap < 0 or cfg['origin_stride_days'] != 10:
        raise ValueError('Insufficient warmup or wrong origin spacing')
    cfg['warmup_days'] += gap % 10
    data = BaselineData(frame, cfg)
    features, y = data.training_data(origin)
    pd.testing.assert_series_equal(y, labels(frame, origin), check_freq=False, check_names=False)
    if features.shape[1] != 27 or not y.index.is_unique:
        raise ValueError('Unexpected tree features or repeated targets')
    return data


def train_tree(data, origin, name, settings, folder, window, stamp, progress):
    opts = settings['tree_parameters'][name].copy()
    opts['iterations' if name == 'catboost' else 'n_estimators'] = settings['epochs']

    class ProgressLog(FitLog):
        def record(self, iteration, *args, **kwargs):
            super().record(iteration, *args, **kwargs)
            if iteration % 20 == 0 or iteration == settings['epochs']:
                progress(iteration)

    log = ProgressLog(folder, '730d_'+window, stamp, interval=10)
    try:
        pred, meta = train_logged(name, data, origin, opts, settings['seed'], settings['threads'], log)
    finally:
        log.close()
    plot_fit(log, name)
    meta.update(epochs=meta['actual_iterations'], history_days=730, weights_saved=False,
                early_stopping=False, smoke=settings['smoke'], tree_training=data.training)
    return pred, meta


def train_tide(frame, origin, window, name, cfg, folder, prefix, progress):
    started = time.perf_counter()
    opts = cfg['optimizer']
    spec = cfg['variants'][name]
    data = DeepData(frame, dict(cfg['training'], history_days=730))
    dataset = data.dataset(origin)
    transform = dataset.transform.save_dict()
    outer = tuple(tensor(a).unsqueeze(0) for a in data.inputs(origin, dataset.transform))
    idx = target_index(origin)
    truth = frame.load_kw.reindex(idx).to_numpy()
    batch = opts['batch_size']
    seed = cfg['seed']
    loader = DataLoader(dataset, batch_size=batch, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    evaluation = DataLoader(dataset, batch_size=batch * 2)
    set_seed(seed, cfg['threads'])
    net = make_tide(cfg['architecture'], spec)
    # Keep dropout and batch order matched after extra adapter initialization.
    set_seed(seed, cfg['threads'])
    opt = torch.optim.AdamW(net.parameters(), lr=opts['learning_rate'], weight_decay=opts['weight_decay'])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=opts['schedule_epochs'], eta_min=opts['minimum_learning_rate'])
    rows = []
    steps = 0
    weights = np.array([1., spec['max_weight'], spec['min_weight']])
    with (folder/f'fit_{prefix}.log').open('w', encoding='utf8', buffering=1) as log, (
        folder/f'loss_{prefix}.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        for epoch in range(1, cfg['epochs'] + 1):
            net.train()
            lr = opt.param_groups[0]['lr']
            for h, past, future, events, target, mask, pw, dw in loader:
                opt.zero_grad(set_to_none=True)
                output = net(h, past, future, events)
                loss = ((output-target).square()*pw).sum()/pw.sum()
                if weights[1] or weights[2]:
                    _, hi, lo = loss_terms(output, target, mask, pw, dw)
                    loss = loss + spec['max_weight'] * hi + spec['min_weight'] * lo
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), opts['gradient_clip'], error_if_nonfinite=True)
                opt.step()
                steps += 1
            schedule.step()
            raw = forecast(net, outer, transform)
            pred = np.maximum(raw, 0.)
            metrics = point_metrics(truth, pred)
            sums, den = np.zeros(3), np.zeros(3)
            with torch.no_grad():
                for h, past, future, events, target, mask, pw, dw in evaluation:
                    terms = loss_terms(net(h, past, future, events), target, mask, pw, dw)
                    dt = np.array([pw.sum().item(), dw.sum().item(), dw.sum().item()])
                    sums += np.array([x.item() for x in terms])*dt
                    den += dt
            terms = sums/den
            row = dict(epoch=epoch, learning_rate=lr, train_total_loss=float(terms@weights),
                       train_point_MSE=terms[0], train_daily_max_MSE=terms[1], train_daily_min_MSE=terms[2],
                       train_point_RMSE_kw=np.sqrt(terms[0])*transform['target_scale'],
                       outer_raw_RMSE_kw=np.sqrt(np.mean((raw-truth)**2)),
                       outer_RMSE_kw=metrics['RMSE'], outer_MAE_kw=metrics['MAE'],
                       outer_WAPE_pct=metrics['WAPE_pct'], optimizer_steps=steps, elapsed_seconds=time.perf_counter()-started)
            if epoch == 1:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            if epoch == 1 or epoch % 10 == 0 or epoch == cfg['epochs']:
                print(name, window, row, file=log)
            rows.append(row)
            progress(epoch)
    save = name in cfg['ablation']
    meta = dict(seed=seed, threads=cfg['threads'], history_days=730, model_id=name, window_id=window,
                parameters=sum(p.numel() for p in net.parameters()), spec=spec, epochs=cfg['epochs'],
                samples=dataset.metadata, optimizer=opts, steps=steps, transform=transform,
                early_stopping=False, weights_saved=save, seconds=time.perf_counter()-started, smoke=cfg['smoke'])
    if save:
        path = folder/f'model_{prefix}.pt'
        torch.save(dict(state_dict=net.state_dict(), architecture=cfg['architecture'], metadata=meta,
                        optimizer=opt.state_dict(), scheduler=schedule.state_dict()), path)
        ck = torch.load(path, map_location='cpu', weights_only=True)
        loaded = make_tide(ck['architecture'], ck['metadata']['spec'])
        loaded.load_state_dict(ck['state_dict'])
        np.testing.assert_array_equal(raw, forecast(loaded, outer, ck['metadata']['transform']))
        meta['reload_verified'] = True
    plot_loss([dict(r, validation_RMSE_kw=None) for r in rows], folder/f'loss_{prefix}.png', name, window)
    return pd.Series(pred, index=idx), meta


def fit(frame, origin, window, name, cfg, folder, stamp, progress, cached):
    prefix = f'730d_{window}_{stamp}'
    if name == 'tcn_x':
        v3_train(frame, origin, window, name, 730, cfg['models'][name], cfg, folder, prefix, progress)
        return
    if name in cfg['tree_parameters']:
        if window not in cached:
            cached[window] = tree_data(frame, origin, cfg)
        series, meta = train_tree(cached[window], origin, name, cfg, folder, window, stamp, progress)
    else:
        series, meta = train_tide(frame, origin, window, name, cfg, folder, prefix, progress)
    truth = frame.load_kw.reindex(series.index)
    score, daily = evaluate_forecast(truth, series)
    score.update(model_id=name, window_id=window, seconds=meta['seconds'])
    save_csv(pd.DataFrame(dict(timestamp=series.index, actual_load_kw=truth.to_numpy(),
                               predicted_load_kw=series.to_numpy())), folder/f'prediction_{prefix}.csv')
    save_csv(daily, folder/f'extrema_{prefix}.csv')
    write_json(folder/f'metrics_{prefix}.json', dict(score=score, fit=meta))
    plot_forecast(truth, series, folder/f'forecast_{prefix}.png', f'{name} 730d {window}')
    seal(folder, prefix)
