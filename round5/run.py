"""Run from the project root with python -m round5.run."""
import argparse
import csv
import json
import os
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

ROOT = Path(__file__).resolve().parents[1]
PLAN = json.loads((ROOT / 'round5/plan.json').read_text(encoding='utf8'))
B_PLAN = json.loads((ROOT / 'round5/plan_b.json').read_text(encoding='utf8'))


def selected_variants():
    """Reproduce the original R4/A2/B6 progression."""
    a2 = PLAN['variants']['A2']
    return {'R4': PLAN['variants']['R4'], 'A2': a2, 'B6': dict(a2, **B_PLAN['B6'])}


def ablation_variants():
    short = PLAN['variants']['R4']
    selected = selected_variants()
    return {
        'tide2_plain': dict(short, event_branch=False, holiday_features=False),
        'tide2_event': dict(short, event_branch=True, holiday_features=False),
        'tide2_holiday': dict(short, event_branch=False),
        'A2': selected['A2'],
        'B6': selected['B6'],
    }


def settings(spec, start, origin):
    # Use identical 28-day warmup for both context lengths.
    available = (origin - start).days - 28
    history = available if spec['history_days'] == 'all' else spec['history_days']
    if history <= 0 or history > available:
        raise ValueError('Insufficient history and warmup')
    return dict(history_days=history, context_days=spec['context_days'],
                warmup_days=28, origin_stride_days=1)


def train(frame, origin, cfg, name, folder, window, calendar):
    import pandas as pd
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from baselines.deep.train import set_seed
    from baselines.deep.data import DeepData
    from baselines.features import target_index
    from holiday_experiment.features import HolidayDeepData
    from holiday_experiment.run import outputs
    from src.validation_protocol import point_metrics
    from systematic.fitting import forecast, tensor
    from round5.model import build_tide, weighted_loss

    spec = cfg['variants'][name]
    training = settings(spec, frame.index.min(), origin)
    data = (HolidayDeepData(frame, training, calendar) if spec.get('holiday_features', True)
            else DeepData(frame, training))
    dataset = data.dataset(origin)
    transform = dataset.transform.save_dict()
    valid = frame.loc[(frame.index >= origin - pd.Timedelta(days=training['history_days']))
                      & (frame.index < origin), 'load_kw'].count()
    if dataset.metadata['unique_target_labels'] != valid:
        raise ValueError('Unexpected training labels')
    outer = tuple(tensor(x).unsqueeze(0) for x in data.inputs(origin, dataset.transform))
    truth = frame.load_kw.reindex(target_index(origin))
    final = cfg.get('forecast', False)
    if final and (truth.notna().any() or dataset.metadata['training_end'] is None
                  or pd.Timestamp(dataset.metadata['training_end']) >= origin):
        raise ValueError('Final forecast requires strictly historical labels and a blank target grid')
    if not final and truth.isna().any():
        raise ValueError('These three development windows require complete truth')
    opts = cfg['optimizer']
    batch = opts['batch_size']
    loader = DataLoader(dataset, batch_size=batch, shuffle=True,
                        generator=torch.Generator().manual_seed(cfg['seed']))
    evaluation = DataLoader(dataset, batch_size=batch * 2)
    args = dict(architecture=cfg['architecture'], context_days=spec['context_days'],
                scales=spec['scales'], adapter=spec.get('adapter'))
    for flag in ('event_branch', 'holiday_features'):
        if flag in spec:
            args[flag] = spec[flag]
    set_seed(cfg['seed'], cfg['threads'])
    model = build_tide(**args)
    set_seed(cfg['seed'], cfg['threads'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=opts['learning_rate'],
                                  weight_decay=opts['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=opts['schedule_epochs'], eta_min=opts['minimum_learning_rate'])
    print('START', name, window, training, flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / f'resume_{window}.pt'
    curve = folder / f'loss_{window}.csv'
    start = 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        loader.generator.set_state(state['shuffle'])
        torch.set_rng_state(state['rng'])
        start = state['epoch']
        pd.DataFrame(state['rows']).to_csv(curve, index=False, header=False)
        print('RESUME', name, window, start, flush=True)
    with curve.open('a' if start else 'w', newline='', encoding='utf8') as stream:
        writer = csv.writer(stream)
        if not start:
            writer.writerow(['epoch', 'learning_rate', 'train_point_RMSE_kw', 'outer_RMSE_kw',
                             'outer_MAE_kw', 'outer_WAPE_pct'])
        for epoch in range(start + 1, cfg['epochs'] + 1):
            model.train()
            lr = optimizer.param_groups[0]['lr']
            for h, past, future, events, y, _, weight, _ in loader:
                optimizer.zero_grad(set_to_none=True)
                err = model(h, past, future, events) - y
                loss = weighted_loss(err, weight, spec)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), opts['gradient_clip'],
                                               error_if_nonfinite=True)
                optimizer.step()
            scheduler.step()
            if final:
                model.eval()
                iter(evaluation)
                writer.writerow([epoch, lr, None, None, None, None])
            else:
                raw = forecast(model, outer, transform)
                pred = np.maximum(raw, 0.)
                score = point_metrics(truth, pred)
                total = denom = 0.
                with torch.no_grad():
                    for h, past, future, events, y, mask, weight, _ in evaluation:
                        err = model(h, past, future, events) - y
                        total += (err.square() * weight * mask).sum().item()
                        denom += weight.sum().item()
                writer.writerow([epoch, lr, np.sqrt(total / denom) * transform['target_scale'],
                                 score['RMSE'], score['MAE'], score['WAPE_pct']])
            stream.flush()
            if epoch % 25 == 0:
                print(name, window, epoch, 'training' if final else score['RMSE'], flush=True)
                if epoch < cfg['epochs']:
                    tmp = checkpoint.with_suffix('.tmp')
                    with curve.open(encoding='utf8', newline='') as saved_curve:
                        rows = list(csv.reader(saved_curve))
                    torch.save(dict(epoch=epoch, model=model.state_dict(), rows=rows,
                                    optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                                    rng=torch.get_rng_state(), shuffle=loader.generator.get_state()), tmp)
                    tmp.replace(checkpoint)
    if final:
        raw = forecast(model, outer, transform)
        pred = np.maximum(raw, 0.)
    meta = dict(model_id=name, window_id=window, seed=cfg['seed'], epochs=cfg['epochs'],
                smoke=cfg['smoke'], training=training, samples=dataset.metadata, spec=spec,
                parameters=sum(p.numel() for p in model.parameters()), early_stopping=False)
    path = folder / f'model_{window}.pt'
    torch.save(dict(state_dict=model.state_dict(), model_args=args, transform=transform,
                    metadata=meta), path)
    saved = torch.load(path, map_location='cpu', weights_only=True)
    restored = build_tide(**saved['model_args'])
    restored.load_state_dict(saved['state_dict'])
    np.testing.assert_array_equal(raw, forecast(restored, outer, saved['transform']))
    meta['reload_verified'] = True
    if final:
        return pd.Series(pred, index=truth.index, name='predicted_load_kw'), meta
    checkpoint.unlink(missing_ok=True)
    outputs(folder, window, pred, meta, truth)
    print('DONE', name, window, score['RMSE'], flush=True)


def initialize_worker():
    import torch
    torch.set_num_interop_threads(1)


def run_window(out, cfg, window):
    from baselines.run import load_inputs
    from baselines.deep.run import verify_marker
    from holiday_experiment.features import HolidayCalendar

    frame, windows, protocol, verify = load_inputs(ROOT, cfg)
    if protocol['audit_run'] != cfg['audit_run']:
        raise ValueError('Audit mismatch')
    role = 'development'
    origin = windows[windows.role == role].set_index('window_id').origin.loc[window]
    calendar = HolidayCalendar()
    for name in cfg['jobs']:
        folder = out / name
        if not verify_marker(folder, window):
            train(frame, origin, cfg, name, folder, window, calendar)
        verify()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol-run', required=True, type=Path)
    parser.add_argument('--smoke', action='store_true', help='Two epochs, for pipeline checks only')
    mode_args = parser.add_mutually_exclusive_group()
    mode_args.add_argument('--forecast', action='store_true', help='Official ten-day forecast with frozen EH-TiDE')
    mode_args.add_argument('--models', nargs='+', choices=list(PLAN['variants']))
    mode_args.add_argument('--selected', action='store_true', help='Train only R4, A2 and B6 from scratch')
    mode_args.add_argument('--holiday-only', action='store_true', help='730-day plain TiDE plus calendar, no event branch')
    mode_args.add_argument('--ablation', action='store_true', help='Train the five TiDE ablation models')
    mode_args.add_argument('--final-seed', type=int, choices=(42, 43, 44),
                           help='Train only the final TiDE model with this seed')
    mode_args.add_argument('--b-reference', type=Path, help='Run B variants against a completed A batch')
    parser.add_argument('--parallel', action='store_true', help='One CPU process per window')
    parser.add_argument('--resume', type=Path, help='Continue a stopped parallel run, skipping verified fits')
    args = parser.parse_args()
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = str(PLAN['threads'])
    os.environ['MPLBACKEND'] = 'Agg'
    import torch
    from baselines.run import load_inputs
    from baselines.deep.variants import effective_config
    from baselines.cpu_logging import write_json
    from holiday_experiment.features import HolidayCalendar
    from round5.report import summarize

    torch.set_num_interop_threads(1)
    base = json.loads((ROOT / 'baselines/deep/config_controlled_v2.json').read_text(encoding='utf8'))
    anchor = effective_config(base, 'tide_weight_decay')
    jobs = list(dict.fromkeys(['R4'] + (args.models or list(PLAN['variants']))))
    cfg = dict(PLAN, protocol_run=args.protocol_run.as_posix(), jobs=jobs, smoke=args.smoke,
               epochs=PLAN['smoke_epochs'] if args.smoke else PLAN['epochs'],
               architecture=anchor['architecture'], optimizer=anchor['optimizer'],
               torch_version=str(torch.__version__))
    frame, windows, protocol, verify = load_inputs(ROOT, cfg)
    cfg['audit_run'] = protocol['audit_run']
    if args.forecast:
        if args.smoke or args.parallel or (cfg['seed'], cfg['epochs']) != (42, 300):
            parser.error('Forecast uses one fixed seed 42 fit for 300 epochs')
        final = windows.loc[windows.role == 'final']
        if final.window_id.tolist() != ['final_20210901'] or final.origin.iloc[0].strftime('%Y%m%d') != '20210901':
            raise ValueError('Unexpected forecast grid')
        cfg.update(forecast=True, jobs=['B6'], variants={'B6': selected_variants()['B6']},
                   windows=final.window_id.tolist())
    if args.final_seed is not None:
        jobs = ['B6']
        cfg.update(seed=args.final_seed, jobs=jobs, variants={'B6': selected_variants()['B6']})
    if args.holiday_only or args.ablation:
        controls = ablation_variants()
        if args.holiday_only:
            controls = {'tide2_holiday': controls['tide2_holiday']}
            cfg['holiday_only'] = True
        else:
            cfg['ablation'] = True
        jobs = list(controls)
        cfg.update(jobs=jobs, variants=controls)
    if args.selected:
        selected = selected_variants()
        jobs = list(selected)
        cfg.update(jobs=jobs, variants=selected, selected=True)
    if args.b_reference:
        from baselines.deep.run import verify_marker
        if args.smoke or not args.parallel:
            parser.error('B uses --parallel with all four full-length candidates')
        reference = args.b_reference.resolve()
        old = json.loads((reference / 'settings.json').read_text(encoding='utf8'))
        if old != cfg:
            parser.error('A batch must match data, model settings and all original jobs')
        for control in ('R4', 'A2'):
            for window in cfg['windows']:
                if not verify_marker(reference / control, window):
                    raise ValueError(f'Invalid reference: {control} {window}')
        jobs = list(B_PLAN)
        cfg.update(jobs=jobs, b_reference=str(reference),
                   variants={n: dict(PLAN['variants']['A2'], **s) for n, s in B_PLAN.items()})
    role = 'final' if args.forecast else 'development'
    origins = windows[windows.role == role].set_index('window_id').origin.loc[cfg['windows']]
    mode = 'b' if args.b_reference else ('smoke' if args.smoke else 'full')
    if args.forecast:
        mode = 'forecast_seed42'
    if args.final_seed is not None:
        mode = f'final_seed{args.final_seed}_' + mode
    if args.selected:
        mode = 'selected_' + mode
    if args.holiday_only:
        mode = 'holiday_only_' + mode
    if args.ablation:
        mode = 'ablation_' + mode
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = ROOT / 'outputs' / 'round5' / f'{stamp}_{mode}_{uuid4().hex[:8]}'
    if args.resume:
        out = args.resume.resolve()
        if not (args.parallel or args.forecast) or out.parent != (ROOT / 'outputs/round5').resolve():
            parser.error('Use --parallel and an existing round5 batch for --resume')
        if json.loads((out / 'settings.json').read_text(encoding='utf8')) != cfg:
            parser.error('Settings differ from the saved run')
    else:
        out.mkdir(parents=True)
    print(out, flush=True)
    if not args.resume:
        write_json(out / 'settings.json', cfg)
    if args.forecast:
        window = cfg['windows'][0]
        if (out / 'submission.csv').exists():
            parser.error('Forecast already exported')
        pred, meta = train(frame, origins.loc[window], cfg, 'B6', out / 'B6', window, HolidayCalendar())
        verify()
        from round5.submission import export
        export(out, cfg, pred, meta)
        (out / 'B6' / f'resume_{window}.pt').unlink(missing_ok=True)
        print('DONE', out / 'submission.csv', flush=True)
        return
    if args.parallel:
        from baselines.deep.run import verify_marker
        from concurrent.futures import wait
        workers = len(origins)
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn'),
                                 initializer=initialize_worker) as pool:
            pending = {pool.submit(run_window, out, cfg, w) for w in origins.index}
            completed = 0
            while pending:
                done, pending = wait(pending, timeout=15)
                for result in done:
                    result.result()
                while completed < len(jobs) and all(
                    verify_marker(out / jobs[completed], w) for w in origins.index
                ):
                    completed += 1
                    summarize(out, cfg, jobs[:completed])
        if completed != len(jobs):
            raise ValueError('Missing or invalid training artifacts')
        verify()
        return
    calendar = HolidayCalendar()
    for name in jobs:
        for window, origin in origins.items():
            train(frame, origin, cfg, name, out / name, window, calendar)
        verify()
        summarize(out, cfg, jobs[:jobs.index(name)+1])


if __name__ == '__main__':
    main()
