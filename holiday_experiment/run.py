"""Fit the two holiday variants against immutable round-four controls."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT/'outputs'/'round4'/'20261218T142331+0800_v4_be520e05'
OUTPUT = ROOT/'outputs'/'holiday_calendar'
MODELS = ('lightgbm','tide2_event')


def train_tide(data, origin, cfg, folder, prefix, progress, *, control=False):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from baselines.deep.train import set_seed
    from baselines.features import target_index
    from src.validation_protocol import point_metrics
    from systematic.fitting import forecast, tensor
    from round4.fit import make_tide
    from holiday_experiment.features import holiday_tide, COLUMNS

    started = time.perf_counter()
    opts, spec = cfg['optimizer'],cfg['variants']['tide2_event']
    dataset = data.dataset(origin)
    transform = dataset.transform.save_dict()
    idx = target_index(origin)
    actual = data.frame.load_kw.reindex(idx).to_numpy()
    outer = tuple(tensor(a).unsqueeze(0) for a in data.inputs(origin,dataset.transform))
    loader = DataLoader(dataset,batch_size=opts['batch_size'],shuffle=True,
                        generator=torch.Generator().manual_seed(cfg['seed']))
    evaluation = DataLoader(dataset,batch_size=opts['batch_size']*2)
    build = make_tide if control else holiday_tide
    set_seed(cfg['seed'],cfg['threads'])
    net = build(cfg['architecture'],spec)
    set_seed(cfg['seed'],cfg['threads'])
    optimizer = torch.optim.AdamW(net.parameters(),lr=opts['learning_rate'],weight_decay=opts['weight_decay'])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,T_max=opts['schedule_epochs'],eta_min=opts['minimum_learning_rate'])
    rows, steps = [], 0
    with (folder/f'fit_{prefix}.log').open('w',encoding='utf8',buffering=1) as log, (
        folder/f'loss_{prefix}.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        for epoch in range(1,cfg['epochs']+1):
            net.train()
            lr = optimizer.param_groups[0]['lr']
            for h,past,future,events,y,_,weight,_ in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = ((net(h,past,future,events)-y).square()*weight).sum()/weight.sum()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),opts['gradient_clip'],error_if_nonfinite=True)
                optimizer.step()
                steps += 1
            schedule.step()
            raw = forecast(net,outer,transform)
            pred = np.maximum(raw,0.)
            score = point_metrics(actual,pred)
            total,denom = 0.,0.
            with torch.no_grad():
                for h,past,future,events,y,mask,weight,_ in evaluation:
                    term = ((net(h,past,future,events)-y).square()*weight*mask).sum()/weight.sum()
                    total += term.item()*weight.sum().item()
                    denom += weight.sum().item()
            row = dict(epoch=epoch,learning_rate=lr,train_total_loss=total/denom,
                       train_point_RMSE_kw=np.sqrt(total/denom)*transform['target_scale'],
                       outer_RMSE_kw=score['RMSE'],outer_MAE_kw=score['MAE'],outer_WAPE_pct=score['WAPE_pct'],
                       optimizer_steps=steps,elapsed_seconds=time.perf_counter()-started)
            if epoch==1:
                writer=csv.DictWriter(stream,fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            if epoch==1 or epoch%10==0 or epoch==cfg['epochs']:
                print(row,file=log)
            rows.append(row)
            progress(epoch)
    metadata = dict(model_id='tide2_event',epochs=cfg['epochs'],smoke=cfg['smoke'],history_days=730,
                    seed=cfg['seed'],threads=cfg['threads'],early_stopping=False,optimizer=opts,spec=spec,
                    transform=transform,calendar_columns=[] if control else COLUMNS,
                    parameters=sum(p.numel() for p in net.parameters()),samples=dataset.metadata,
                    steps=steps,seconds=time.perf_counter()-started)
    if not control:
        path = folder/f'model_{prefix}.pt'
        torch.save(dict(state_dict=net.state_dict(),architecture=cfg['architecture'],metadata=metadata),path)
        check = torch.load(path,map_location='cpu',weights_only=True)
        restored = build(check['architecture'],check['metadata']['spec'])
        restored.load_state_dict(check['state_dict'])
        np.testing.assert_array_equal(raw,forecast(restored,outer,check['metadata']['transform']))
        metadata['reload_verified'] = True
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    x=[r['epoch'] for r in rows]
    for field,label in [('train_point_RMSE_kw','Training'),('outer_RMSE_kw','Development')]:
        axes[0].plot(x,[r[field] for r in rows],label=label)
    axes[0].legend()
    axes[0].set(xlabel='Epoch',ylabel='RMSE (kW)')
    axes[1].plot(x,[r['train_total_loss'] for r in rows])
    axes[1].set(xlabel='Epoch',ylabel='Training loss')
    fig.savefig(folder/f'loss_{prefix}.png',dpi=130)
    plt.close(fig)
    return pred,metadata


def outputs(folder, prefix, pred, meta, actual):
    import pandas as pd
    from baselines.deep.run import seal
    from baselines.cpu_logging import plot_forecast
    from src.data_audit import save_csv
    from src.validation_protocol import evaluate_forecast
    from round4.run import write

    y = pd.Series(pred,index=actual.index)
    score,daily = evaluate_forecast(actual,y)
    save_csv(pd.DataFrame(dict(timestamp=actual.index,actual_load_kw=actual.to_numpy(),
                               predicted_load_kw=y.to_numpy())),folder/f'prediction_{prefix}.csv')
    save_csv(daily,folder/f'extrema_{prefix}.csv')
    write(folder/f'metrics_{prefix}.json',dict(score=score,fit=meta))
    plot_forecast(actual,y,folder/f'forecast_{prefix}.png',prefix)
    seal(folder,prefix)


def run(smoke=False, resume=None):
    import importlib.metadata
    import msvcrt
    import numpy as np
    import pandas as pd
    import torch
    from baselines.deep.controlled_report import checked_prediction, valid_marker
    from baselines.deep.data import DeepData
    from baselines.features import target_index
    from baselines.run import load_inputs
    from round4.fit import labels, tree_data, train_tree
    from round4.run import fingerprints, now, read, sha, write
    from holiday_experiment.features import CALENDAR_FILE, COLUMNS, HolidayCalendar, HolidayDeepData, HolidayTreeData
    from holiday_experiment.report import build_report

    OUTPUT.mkdir(parents=True,exist_ok=True)
    with (OUTPUT/('smoke.lock' if smoke else 'training.lock')).open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        source_paths = [Path(__file__), CALENDAR_FILE, *CALENDAR_FILE.parent.glob('*.py')]
        source_hashes = {p.relative_to(ROOT).as_posix():sha(p) for p in source_paths}
        baseline = read(PARENT/'manifest.json')
        original_hashes = fingerprints()
        versions = {name: importlib.metadata.version(name) for name in baseline['versions']}
        if baseline['status']!='completed' or baseline['sources']!=original_hashes or baseline['versions']!=versions:
            raise ValueError('Round-four inputs, source code or environment differ')
        cfg = read(PARENT/'settings.json')
        if cfg['epochs']!=300 or cfg['history_days']!=730 or cfg['training']['context_days']!=14 or cfg['early_stopping']:
            raise ValueError('Unexpected controlled setup')
        frame, windows, _, verify = load_inputs(ROOT,cfg)
        ids = cfg['windows'][:1] if smoke else cfg['windows']
        origins = dict(zip(windows.window_id,windows.origin))
        holiday = HolidayCalendar()
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        settings = dict(cfg,smoke=smoke,epochs=2 if smoke else 300)
        plan = dict(windows=ids,models=list(MODELS),columns=COLUMNS,epochs=settings['epochs'],
                    predecessor=PARENT.name,predecessor_settings=sha(PARENT/'settings.json'),
                    sources={**original_hashes,**source_hashes},versions=versions,smoke=smoke,
                    calendar_region='Mainland China national holiday calendar, assumed for the unnamed region')
        stamp = resume or now().replace('-','').replace(':','').replace('+','_')+('_check_' if smoke else '_holiday_')+uuid.uuid4().hex[:8]
        if Path(stamp).name!=stamp or ':' in stamp or '..' in stamp:
            raise ValueError('Invalid run ID')
        job = OUTPUT/stamp
        active = OUTPUT/'active.json'
        if not smoke and not resume and active.exists():
            prior = read(active)['run_id']
            if read(OUTPUT/prior/'progress.json')['status'] != 'completed':
                raise ValueError('Use explicit resume for the existing run')
        if resume:
            state=read(job/'manifest.json')
            if state['status']=='completed' or read(job/'plan.json')!=plan:
                raise ValueError('Resume input or settings mismatch')
            state.pop('error',None)
        else:
            job.mkdir()
            write(job/'plan.json',plan)
            for rel in source_hashes:
                dest=job/'snapshot'/rel
                dest.parent.mkdir(parents=True,exist_ok=True)
                dest.write_bytes((ROOT/rel).read_bytes())
            state=dict(run_id=stamp,started_local=now(),smoke=smoke)
        state.update(process_id=os.getpid(),expected_fits=2 if smoke else 6,completed_fits=0)
        with (job/f'console_{stamp}.log').open('a',encoding='utf8',buffering=1) as console:
            def tell(msg):
                print(now(),msg,flush=True)
                print(now(),msg,file=console)
            def status(value, **fields):
                state.update(fields,status=value,updated_local=now())
                write(job/'progress.json',state)
                if fields.get('epoch') in (None,0,settings['epochs']) or value!='running':
                    write(job/'manifest.json',state)
            try:
                status('running',stage='preflight',epoch=None)
                if not smoke:
                    write(active,dict(run_id=stamp))
                matches = {}
                for model in MODELS:
                    for w in ids:
                        origin=origins[w]
                        idx=target_index(origin)
                        actual=frame.load_kw.reindex(idx)
                        reference=PARENT/model
                        ref_prefix=f'730d_{w}_{PARENT.name}'
                        if not valid_marker(reference,ref_prefix):
                            raise ValueError(f'Invalid baseline {model} {w}')
                        old=read(reference/f'metrics_{ref_prefix}.json')
                        old_score,_,old_pred,_=checked_prediction(reference/f'prediction_{ref_prefix}.csv',frame,origin,old['score'])
                        if old['fit']['epochs']!=300 or old_score['valid_points']!=960:
                            raise ValueError('Invalid control epoch or evaluation population')
                        if smoke and model=='tide2_event':
                            test=job/'smoke_control'
                            test.mkdir(exist_ok=True)
                            train_tide(DeepData(frame,cfg['training']),origin,settings,test,'control',lambda step:None,control=True)
                            fields=['train_point_RMSE_kw','outer_RMSE_kw','optimizer_steps']
                            np.testing.assert_allclose(pd.read_csv(test/'loss_control.csv')[fields],
                                pd.read_csv(reference/f'loss_{ref_prefix}.csv',nrows=2)[fields],rtol=1e-8)
                            tell('TiDE control reproduced for epochs 1 and 2')
                        dest=job/model
                        dest.mkdir(exist_ok=True)
                        prefix=f'730d_{w}_{stamp}'
                        status('running',stage='training',active_model=model,window=w,epoch=0)
                        report_progress=lambda epoch:status('running',epoch=epoch)
                        if not valid_marker(dest,prefix):
                            tell(f'START {model} {w} {settings["epochs"]} rounds')
                            if model=='lightgbm':
                                base=tree_data(frame,origin,cfg)
                                augmented=HolidayTreeData(frame,base.training,holiday)
                                x,y=augmented.training_data(origin)
                                base_x,base_y=base.training_data(origin)
                                pd.testing.assert_series_equal(y,base_y)
                                pd.testing.assert_frame_equal(x[base_x.columns],base_x)
                                pred,meta=train_tree(augmented,origin,model,settings,dest,w,stamp,report_progress)
                            else:
                                pred,meta=train_tide(HolidayDeepData(frame,cfg['training'],holiday),
                                                     origin,settings,dest,prefix,report_progress)
                            outputs(dest,prefix,pred,meta,actual)
                        if not valid_marker(dest,prefix):
                            raise ValueError('Missing or changed trial artifacts')
                        trained=read(dest/f'metrics_{prefix}.json')
                        meta=trained['fit']
                        count=meta.get('training_points',meta.get('samples',{}).get('unique_target_labels'))
                        if (count!=len(labels(frame,origin)) or settings['epochs']!=meta['epochs']
                                or (model=='tide2_event' and not meta['reload_verified'])):
                            raise ValueError('Training population or checkpoint mismatch')
                        if not smoke:
                            old_count=old['fit'].get('training_points',old['fit'].get('samples',{}).get('unique_target_labels'))
                            if old_count != count:
                                raise ValueError('Training label count differs from baseline')
                        stage_score,_,pred_frame,_=checked_prediction(dest/f'prediction_{prefix}.csv',frame,origin,trained['score'])
                        if stage_score['truth_signature'] != old_score['truth_signature']:
                            raise ValueError('Scenario label mismatch')
                        dates=holiday.features(idx,origin)
                        for kind,score,values in [('original',old_score,old_pred),('holiday',stage_score,pred_frame)]:
                            matches[model,w,kind]=(score,values,dates)
                        status('running',epoch=settings['epochs'],completed_fits=state['completed_fits']+1)
                        tell(f'DONE {state["completed_fits"]}/{state["expected_fits"]} {model} {w}')
                status('running',stage='report',epoch=None,active_model=None,window=None)
                build_report(job,plan,matches)
                verify()
                if fingerprints()!=original_hashes or any(sha(ROOT/p)!=h for p,h in source_hashes.items()):
                    raise ValueError('Source changed during run')
                status('completed',stage='completed',finished_local=now(),report=str(job/'report.md'))
                tell('FINISHED '+stamp)
            except Exception:
                status('failed',error=traceback.format_exc())
                tell(state['error'])
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--resume')
    parser.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    opts = parser.parse_args()
    if opts.worker:
        run(opts.smoke,opts.resume)
        return
    env = dict(os.environ,PYTHONHASHSEED='42',CUDA_VISIBLE_DEVICES='',MPLBACKEND='Agg',
               PYTHONUNBUFFERED='1',PYTHONIOENCODING='utf8')
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        env[name]='4'
    raise SystemExit(subprocess.call([sys.executable,'-m','holiday_experiment.run','--worker',*sys.argv[1:]],
                                    cwd=ROOT,env=env))


if __name__=='__main__':
    main()
