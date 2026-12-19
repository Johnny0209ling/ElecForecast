"""Sequential, resumable main comparison with three seeds and final-epoch scoring."""
import argparse
from copy import deepcopy
import importlib.metadata
import json
import os
from pathlib import Path
import time
import traceback
import uuid

import numpy as np
import pandas as pd
import torch

from baselines.deep.controlled_report import checked_prediction, valid_marker
from baselines.run import load_inputs
from round4.run import ROOT, fingerprints, labels, now, read, sha, write
from .fit import train

PLAN = ROOT/'main_comparison/plan.json'
OUTPUT = ROOT/'outputs/main_comparison'


def source_hashes():
    paths = [*PLAN.parent.glob('*.py'), PLAN, *ROOT.glob('holiday_experiment/*.py'),
             ROOT/'holiday_experiment/calendar.json',ROOT/'src/event_diagnostics.py']
    return {**fingerprints(),**{p.relative_to(ROOT).as_posix():sha(p) for p in paths}}


def jobs(plan, smoke):
    windows = plan['windows'][:1] if smoke else plan['windows']
    seeds = [42] if smoke else plan['seeds']
    result = []
    for model in ('ridge','sarimax_fourier','catboost','ours','tide_original'):
        for seed in ([42] if model in plan['deterministic'] else seeds):
            if not smoke and seed==42 and model in ('catboost','ours'):
                continue
            for window in windows:
                result.append((model,seed,window))
    if len(result) != (5 if smoke else 27):
        raise ValueError('Unexpected job count')
    return result


def reused(plan):
    refs = {}
    for w in plan['windows']:
        for model in ['ours','catboost','multiweek_mean','seasonal_day']:
            if model=='ours':
                group = ROOT/plan['holiday']
                folder = group/'tide2_event'
            elif model=='catboost':
                group = ROOT/plan['round4']
                folder = group/model
            else:
                group = ROOT/plan['rules']
                folder = group.parent.parent/model/group.name
            prefix = f'{w}_{group.name}' if model in ('multiweek_mean','seasonal_day') else f'730d_{w}_{group.name}'
            refs[model,42,w] = (folder,prefix)
    return refs


def inspect(folder, prefix, frame, origin, model, expected_epochs, expected_seed=None):
    if not valid_marker(folder,prefix):
        raise ValueError('Invalid marker '+str(folder/prefix))
    saved = read(folder/f'metrics_{prefix}.json')
    score,daily,prediction,proof = checked_prediction(folder/f'prediction_{prefix}.csv',
                                                      frame,origin,saved['score'])
    if score['valid_points'] != 960 or score['complete_days'] != 10:
        raise ValueError('Incomplete evaluation grid')
    meta = saved.get('fit',saved.get('training',{}))
    if model not in ('multiweek_mean','seasonal_day'):
        if expected_seed is not None and meta['seed'] != expected_seed:
            raise ValueError('Seed mismatch')
        if meta['history_days'] != 730 or meta.get('early_stopping',False):
            raise ValueError('History or stopping policy mismatch')
        if model in ('ours','tide_original','catboost'):
            if meta['epochs'] != expected_epochs:
                raise ValueError('Epoch budget mismatch')
            curves = pd.read_csv(folder/f'loss_{prefix}.csv')
            if curves['iteration' if model=='catboost' else 'epoch'].tolist()!=list(range(1,expected_epochs+1)):
                raise ValueError('Incomplete curve')
            if model!='catboost' and not np.isclose(curves.outer_RMSE_kw.iloc[-1],score['RMSE']):
                raise ValueError('Final prediction and epoch mismatch')
        if model=='sarimax_fourier' and not meta.get('converged',False):
            raise ValueError('SARIMAX did not converge')
        has_weight = (folder/f'model_{prefix}.pt').exists()
        if has_weight != (model=='ours') or (model=='ours' and not meta.get('reload_verified')):
            raise ValueError('Weight policy or reload mismatch')
    return score,proof


def run(smoke=False, resume=None):
    import msvcrt
    OUTPUT.mkdir(parents=True,exist_ok=True)
    with (OUTPUT/('smoke.lock' if smoke else 'training.lock')).open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        plan = read(PLAN)
        parent = ROOT/plan['round4']
        prior = read(parent/'manifest.json')
        sources = source_hashes()
        versions = {k:importlib.metadata.version(k) for k in prior['versions']}
        if prior['status']!='completed' or prior['sources']!=fingerprints() or versions!=prior['versions']:
            raise ValueError('Round-four source or library mismatch')
        cfg = read(parent/'settings.json')
        if cfg['epochs']!=300 or cfg['history_days']!=730 or plan['seeds']!=[42,43,44]:
            raise ValueError('Unexpected formal settings')
        original = read(ROOT/plan['original_tide_config'])
        original['save_weights_for_models']=[]
        original['training']['history_days']=730
        frame,windows,_,verify_inputs=load_inputs(ROOT,cfg)
        chosen=windows[windows.window_id.isin(plan['windows'])]
        if len(chosen)!=3 or not chosen.role.eq('development').all():
            raise ValueError('Missing development windows')
        origins=dict(zip(chosen.window_id,chosen.origin))
        references=reused(plan)
        for (model,seed,w),(folder,prefix) in references.items():
            inspect(folder,prefix,frame,origins[w],model,300,seed)
        frozen = dict(plan=plan,smoke=smoke,cfg=cfg,original=original,sources=sources,versions=versions,
                      references=[dict(model=m,seed=s,window=w,folder=str(f),prefix=p,
                                       marker_sha256=sha(f/f'success_{p}.json'))
                                  for (m,s,w),(f,p) in references.items()])
        stamp=resume or now().replace('-','').replace(':','').replace('+','_')+('_check_' if smoke else '_main_')+uuid.uuid4().hex[:8]
        if Path(stamp).name!=stamp or '..' in stamp or ':' in stamp:
            raise ValueError('Invalid run')
        group=OUTPUT/stamp
        if not smoke and not resume and (OUTPUT/'active.json').exists():
            active=read(OUTPUT/'active.json')['run_id']
            if read(OUTPUT/active/'progress.json')['status']!='completed':
                raise ValueError('Resume the existing batch '+active)
        if resume:
            state=read(group/'manifest.json')
            if state['status']=='completed' or read(group/'settings.json')!=frozen:
                raise ValueError('Changed resume configuration')
            state.setdefault('resumes',[]).append(dict(time=now(),last_error=state.pop('error',None)))
        else:
            group.mkdir()
            write(group/'settings.json',frozen)
            for path in sources:
                dest=group/'snapshot'/path
                dest.parent.mkdir(parents=True,exist_ok=True)
                dest.write_bytes((ROOT/path).read_bytes())
            state=dict(run_id=stamp,smoke=smoke,started_local=now())
        tasks=jobs(plan,smoke)
        state.update(process_id=os.getpid(),completed_fits=0,expected_fits=len(tasks),active_model=None,
                     seed=None,window=None,epoch=None,failures=[])
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        with (group/f'console_{stamp}.log').open('a',encoding='utf8',buffering=1) as log:
            def tell(text):
                print(now(),text,file=log)
                print(now(),text,flush=True)
            def status(value,**fields):
                state.update(fields,status=value,updated_local=now())
                write(group/'progress.json',state)
                if fields.get('epoch') in (None,0,300) or value!='running':
                    write(group/'manifest.json',state)
            try:
                status('running',stage='preflight')
                if not smoke:
                    write(OUTPUT/'active.json',dict(run_id=stamp))
                tell('All inherited control and rule forecasts verified')
                if smoke:
                    cfg.update(epochs=2,smoke=True)
                else:
                    cfg['smoke']=False
                for model,seed,w in tasks:
                    if source_hashes()!=sources:
                        raise ValueError('Source changed during run')
                    dest=group/model/f'seed_{seed}'
                    dest.mkdir(parents=True,exist_ok=True)
                    prefix=f'730d_{w}_{stamp}'
                    status('running',stage='training',active_model=model,seed=seed,window=w,epoch=0)
                    try:
                        if not valid_marker(dest,prefix):
                            tell(f'START {model} seed={seed} {w}')
                            train(frame,origins[w],model,seed,w,cfg,original,dest,stamp,
                                  lambda step:status('running',epoch=step))
                        inspect(dest,prefix,frame,origins[w],model,cfg['epochs'],seed)
                    except Exception:
                        if model!='sarimax_fourier':
                            raise
                        error=traceback.format_exc()
                        state['failures'].append(dict(model=model,window=w,error=error))
                        status('running',stage='recorded_sarimax_failure')
                        tell(error)
                        continue
                    references[model,seed,w]=(dest,prefix)
                    state['completed_fits']+=1
                    status('running',epoch=cfg['epochs'] if model in ('ours','tide_original','catboost') else None)
                    tell(f'DONE {state["completed_fits"]}/{len(tasks)} {model} seed={seed} {w}')
                    if smoke and model=='ours':
                        old=ROOT/plan['holiday']/'tide2_event'
                        old_prefix=f'730d_{w}_{old.parent.name}'
                        columns=['learning_rate','train_total_loss','outer_RMSE_kw','optimizer_steps']
                        np.testing.assert_allclose(pd.read_csv(dest/f'loss_{prefix}.csv')[columns],
                            pd.read_csv(old/f'loss_{old_prefix}.csv',nrows=2)[columns],rtol=1e-8)
                        tell('Ours seed42 reproduces the existing first two epochs')
                if state['failures']:
                    raise RuntimeError('SARIMAX failure recorded. Other independent training tasks completed. Inspect manifest.')
                status('running',stage='report',active_model=None,seed=None,window=None,epoch=None)
                from .report import build_report
                build_report(group,plan,references,frame,origins,smoke)
                verify_inputs()
                if source_hashes()!=sources or state['completed_fits']!=len(tasks):
                    raise ValueError('Final integrity mismatch')
                status('completed',stage='completed',finished_local=now(),report=str(group/'report.md'))
                tell('FINISHED '+stamp)
            except Exception:
                status('failed',error=traceback.format_exc())
                tell(state['error'])
                raise


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--resume')
    args=parser.parse_args()
    if os.environ.get('PYTHONHASHSEED')!='42':
        raise SystemExit('Use python -m main_comparison.launch')
    run(args.smoke,args.resume)
