"""One local sequential worker. Verified fits are reused on explicit resume."""
import argparse
from datetime import datetime, timezone, timedelta
import importlib.metadata
import json
import os
from pathlib import Path
import time
import traceback
import uuid

from systematic.queue import ROOT, OUTPUT as V3, sources, sha, read
from baselines.deep.controlled_report import baseline_config, checked_prediction, valid_marker
from baselines.run import load_inputs
from round4.fit import fit, labels
import numpy as np
import pandas as pd
import torch

OUTPUT = ROOT/'outputs/round4'
PLAN = ROOT/'round4/plan.json'
TZ = timezone(timedelta(hours=8))


def now():
    return datetime.now(TZ).isoformat(timespec='seconds')


def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding='utf8')
    for retry in range(10):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if retry == 9:
                raise
            time.sleep(.15)


def fingerprints():
    files = [PLAN, *PLAN.parent.glob('*.py')]
    return {**sources(), **{p.relative_to(ROOT).as_posix():sha(p) for p in files}}


def prepare(plan):
    ref = V3/plan['reference']
    prev = read(ref/'manifest.json')
    base = read(ref/'settings.json')
    if (prev['status'] != 'completed' or prev['smoke'] or prev['completed_fits'] != 68
            or prev['sources'] != sources() or sha(ref/'settings.json') != plan['settings_sha256']
            or plan['windows'] != base['scale_windows'] or base['optimizer']['early_stopping']
            or any(plan[k] != base[k] for k in ['seed','threads','epochs'])
            or plan['history_days'] != 730 or plan['early_stopping']):
        raise ValueError('Incompatible v3, budget or source files')
    for k, v in prev['versions'].items():
        if importlib.metadata.version(k) != v:
            raise ValueError('Changed library: '+k)
    _, trees = baseline_config(ROOT, base)
    cfg = dict(base, **plan)
    cfg['training']['history_days'] = cfg['tree_training']['history_days'] = 730
    cfg['tree_parameters'] = {n:trees['models'][n] for n in ['catboost','lightgbm','xgboost']}
    cfg['variants'] = {plan['reuse']: dict(event=False, max_weight=0., min_weight=0.), **plan['ablation']}
    frame, windows, _, verify = load_inputs(ROOT, cfg)
    windows = windows[windows.window_id.isin(plan['windows'])]
    if len(windows) != 3 or not windows.role.eq('development').all():
        raise ValueError('Only the three fixed development dates allowed')
    origins = dict(zip(windows.window_id, windows.origin))
    proofs = {}
    for w, origin in origins.items():
        if (origin-frame.index.min()).days < 758:
            raise ValueError('History and warmup truncated')
        folder = ref/cfg['reuse']
        prefix = '730d_'+w+'_'+ref.name
        if not valid_marker(folder, prefix):
            raise ValueError('Invalid v3 anchor files')
        record = read(folder/f'metrics_{prefix}.json')
        verify_fit(record['fit'], cfg, cfg['reuse'], labels(frame, origin))
        score, _, _, proof = checked_prediction(folder/f'prediction_{prefix}.csv', frame, origin, record['score'])
        if score['valid_points'] != 960 or score['complete_days'] != 10:
            raise ValueError('Incomplete development window')
        proof['marker'] = sha(folder/f'success_{prefix}.json')
        proof['training_points'] = record['fit']['samples']['unique_target_labels']
        proofs[w] = proof
    cfg['anchor_proofs'] = proofs
    return cfg, frame, origins, verify


def verify_fit(meta, cfg, name, y):
    n = meta.get('training_points',meta.get('samples',{}).get('unique_target_labels'))
    if (n != len(y) or meta['seed'] != cfg['seed'] or meta['epochs'] != cfg['epochs']
            or meta['early_stopping'] or meta['history_days'] != 730 or meta['smoke'] != cfg['smoke']):
        raise ValueError('Mismatched training population or budget: '+name)
    if name == cfg['reuse'] and not cfg['smoke']:
        if meta['spec'] != cfg['models'][name] or meta['optimizer'] != cfg['optimizer']:
            raise ValueError('Incompatible reused TiDE')
    if name in cfg['ablation'] or (name == cfg['reuse'] and not cfg['smoke']):
        if not meta.get('reload_verified'):
            raise ValueError('Missing weight verification')


def jobs(cfg):
    groups = [('benchmark', list(cfg['benchmark'])), ('ablation',list(cfg['ablation']))]
    if cfg['smoke']:
        groups[0][1].append(cfg['reuse'])
    windows = cfg['windows'][:1] if cfg['smoke'] else cfg['windows']
    result = [(stage,m,w) for stage,names in groups for m in names for w in windows]
    if len(result) != (8 if cfg['smoke'] else 21) or len(set(x[1:] for x in result)) != len(result):
        raise ValueError('Unexpected job count')
    return result


def run(smoke=False, resume=None):
    import msvcrt
    OUTPUT.mkdir(parents=True,exist_ok=True)
    lock = (OUTPUT/('smoke.lock' if smoke else 'worker.lock')).open('a+b')
    lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    stamp = resume or datetime.now(TZ).strftime('%Y%m%dT%H%M%S%z')+('_check_' if smoke else '_v4_')+uuid.uuid4().hex[:8]
    if Path(stamp).name != stamp or '..' in stamp or ':' in stamp:
        raise ValueError('Invalid batch')
    folder = OUTPUT/stamp
    if resume and not (folder/'manifest.json').is_file():
        raise ValueError('Unknown batch')
    if not smoke and not resume and (OUTPUT/'active.json').exists():
        old = read(OUTPUT/'active.json')['run_id']
        if read(OUTPUT/old/'manifest.json')['status'] != 'completed':
            raise ValueError('Resume the existing batch: '+old)
    folder.mkdir(exist_ok=bool(resume))
    src = fingerprints()
    versions = {n:importlib.metadata.version(n) for n in ['torch','numpy','pandas','matplotlib','catboost','xgboost','lightgbm','scikit-learn']}
    state = dict(run_id=stamp, started_local=now(), smoke=smoke, sources=src, versions=versions)
    if resume:
        state = read(folder/'manifest.json')
        if (state['sources'] != src or state['versions'] != versions or state['smoke'] != smoke
                or state['run_id'] != stamp or state['status'] == 'completed'):
            raise ValueError('Resume refused')
        state.setdefault('resumes',[]).append(dict(time=now(), last_error=state.pop('error',None)))
    else:
        for rel in src:
            dest = folder/'snapshot'/rel
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes((ROOT/rel).read_bytes())
    state.update(process_id=os.getpid(), completed_fits=0, expected_fits=8 if smoke else 21,
                 completed_stages=[], active_model=None, window=None, epoch=None, stage='preflight')
    monitor = (folder/f'monitor_{stamp}.jsonl').open('a',encoding='utf8',buffering=1)
    log = (folder/f'console_{stamp}.log').open('a',encoding='utf8',buffering=1)
    last = [0.]
    def message(line):
        print(now(),line,file=log)
        print(now(),line,flush=True)
    def status(value, **kw):
        state.update(kw,status=value,updated_local=now())
        view = {k:v for k,v in state.items() if k not in ['sources','versions']}
        write(folder/'progress.json',view)
        if kw.get('epoch') in (None,0,300) or value != 'running':
            write(folder/'manifest.json',state)
        if time.monotonic()-last[0]>=60 or kw.get('epoch') in (None,0) or value!='running':
            monitor.write(json.dumps(dict(view,cpu_seconds=time.process_time()),ensure_ascii=False)+'\n')
            last[0] = time.monotonic()
    try:
        status('initializing')
        if not smoke:
            write(OUTPUT/'active.json',dict(run_id=stamp))
        torch.set_num_interop_threads(1)
        torch.set_num_threads(4)
        cfg, frame, origins, verify = prepare(read(PLAN))
        if smoke:
            cfg.update(smoke=True,epochs=2)
        if resume and (folder/'settings.json').exists() and read(folder/'settings.json') != cfg:
            raise ValueError('Configuration or anchor changed')
        write(folder/'settings.json',cfg)
        message('Verified three v3 anchors and inputs. '+stamp)
        cache = {}
        for stage in ['benchmark','ablation']:
            for phase, name, w in jobs(cfg):
                if phase != stage:
                    continue
                if fingerprints()!=src:
                    raise ValueError('Source changes detected')
                dest = folder/name
                dest.mkdir(exist_ok=True)
                prefix = '730d_'+w+'_'+stamp
                status('running', stage=stage, active_model=name, window=w, epoch=0)
                if not valid_marker(dest,prefix):
                    message(f'START {name} {w} {cfg["epochs"]} rounds')
                    fit(frame, origins[w], w, name, cfg, dest, stamp,
                        lambda step:status('running',epoch=step),cache)
                else:
                    message('Verified previously completed '+prefix+' '+name)
                if not valid_marker(dest,prefix):
                    raise ValueError('Invalid fit marker')
                saved = read(dest/f'metrics_{prefix}.json')
                verify_fit(saved['fit'], cfg, name, labels(frame,origins[w]))
                checked_prediction(dest/f'prediction_{prefix}.csv',frame,origins[w],saved['score'])
                if smoke and name==cfg['reuse']:
                    old = V3/cfg['reference']/name/f'loss_730d_{w}_{cfg["reference"]}.csv'
                    columns = ['outer_raw_RMSE_kw','train_point_RMSE_kw','optimizer_steps']
                    np.testing.assert_allclose(pd.read_csv(dest/f'loss_{prefix}.csv')[columns],
                        pd.read_csv(old,nrows=2)[columns], rtol=1e-6)
                    message('Reproduced v3 anchor epochs 1 and 2')
                state['completed_fits'] += 1
                message(f'DONE {state["completed_fits"]}/{state["expected_fits"]} {name} {w}')
                status('running',epoch=cfg['epochs'])
            cache.clear()
            status('running',stage=stage+'_report',active_model=None,window=None,epoch=None)
            from round4.report import report
            report(folder, cfg, frame, origins, stage)
            state['completed_stages'].append(stage)
            status('running')
            message('REPORT '+stage)
        verify()
        if fingerprints()!=src or state['completed_fits'] != state['expected_fits']:
            raise ValueError('Final integrity check failed')
        status('completed',stage='completed',finished_local=now(),final_report=str(folder/'reports/ablation'))
        message('FINISHED '+stamp)
    except Exception:
        status('failed',error=traceback.format_exc())
        message(state['error'])
        raise
    finally:
        monitor.close()
        log.close()
        lock.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--resume')
    args=parser.parse_args()
    if os.environ.get('PYTHONHASHSEED') != '42':
        raise SystemExit('Use python -m round4.launch')
    run(args.smoke,args.resume)
