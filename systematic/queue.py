"""Guarded, resumable local queue. No numerical imports until v2 has finished."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from datetime import datetime, timezone, timedelta
from pathlib import Path
import sys
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT/'outputs/systematic_experiments'
PLAN = ROOT/'systematic/plan.json'
LOCAL = timezone(timedelta(hours=8))


def now():
    return datetime.now(LOCAL).isoformat(timespec='seconds')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def sources():
    files = [PLAN, *PLAN.parent.glob('*.py')]
    files.extend((ROOT/'baselines').glob('*.py'))
    files.extend((ROOT/'baselines/deep').glob('*.py'))
    files.extend([ROOT/'src/validation_protocol.py', ROOT/'src/data_audit.py'])
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in files}


def previous(plan):
    rid = plan['predecessor']
    folder = ROOT/'outputs/controlled_experiments/_comparisons'/rid
    return read(folder/f'manifest_{rid}.json'), read(folder/f'progress_{rid}.json')


def ready(plan):
    manifest, progress = previous(plan)
    if manifest['status'] != 'completed' or progress['status'] != 'completed':
        return False
    rid = plan['predecessor']
    if any(row['run_id'] != rid or row['completed_fits'] != 40 or len(row['completed_stages']) != 4
           for row in (manifest, progress)) or manifest['failed'] or manifest['configuration']['mode'] != 'controlled_development':
        raise ValueError('Predecessor has not validated all 40 fits')
    directory = Path(manifest['final_report'])
    analysis = read(directory/f'manifest_{rid}.json')
    hashes = analysis['artifact_sha256']
    if (analysis['status'] != 'completed' or analysis['stage'] != '4_stratified_analysis'
            or len(analysis['prediction_verification']) != 76
            or not {'.md','.csv','.png','.pdf'} <= {Path(f).suffix for f in hashes}
            or any(sha(directory/f) != h for f,h in hashes.items())):
        raise ValueError('Incomplete or altered predecessor report')
    return True


def tasks(plan):
    jobs = [('backbones', n, 365, w) for n in plan['backbones'] for w in plan['windows']]
    jobs.extend(('scale', n, d, w) for n in plan['scale_models'] for d in plan['history_days']
                if d != 365 for w in plan['scale_windows'])
    jobs.extend(('representation', n, 365, w) for n in plan['representation'] for w in plan['windows'])
    if len(jobs) != len(set(job[1:] for job in jobs)):
        raise ValueError('Duplicate jobs')
    return jobs


def make_settings(plan, smoke):
    old, _ = previous(plan)
    config = old['configuration']
    from baselines.deep.variants import effective_config
    anchor = effective_config(config, 'tide_weight_decay')
    ref = ROOT/config['reference_run']
    cpu = read(ref/f'config_{ref.name}.json')
    if (config['windows'] != plan['windows'] or config['windows'] != cpu['windows']
            or (plan['seed'],plan['threads'],plan['epochs']) != (42,4,300)
            or anchor['optimizer']['early_stopping'] or anchor['optimizer']['max_epochs'] != 300
            or anchor['training']['context_days'] != 14 or cpu['training']['history_days'] != 365
            or old['config_sha256'] != sha(ROOT/'baselines/deep/config_controlled_v2.json')):
        raise ValueError('Incompatible development plan')
    return dict(plan, smoke=smoke, epochs=2 if smoke else plan['epochs'], threads=1 if smoke else plan['threads'],
                protocol_run=config['protocol_run'], reference_run=config['reference_run'],
                optimizer=anchor['optimizer'], architecture=anchor['architecture'],
                training=anchor['training'], tree_training=cpu['training'])


def execute(plan, group, state, status, message, smoke):
    import torch
    from baselines.run import load_inputs
    from baselines.deep.controlled_report import validate_reference, valid_marker
    from .fitting import train
    from .report import report
    torch.set_num_threads(plan['threads'] if not smoke else 1)
    torch.set_num_interop_threads(1)
    settings = make_settings(plan, smoke)
    frame, windows, _, verify = load_inputs(ROOT, settings)
    windows = windows[windows.window_id.isin(plan['windows'])]
    if len(windows) != 4 or not windows.role.eq('development').all():
        raise ValueError('Expected exactly four development windows')
    origins = dict(zip(windows.window_id, windows.origin))
    for stage, name, days, window in tasks(plan):
        if (origins[window]-frame.index.min()).days < days + 28:
            raise ValueError('Not enough history for ' + window)
    validate_reference(ROOT, settings, windows)
    frozen = group/'settings.json'
    if frozen.exists() and read(frozen) != settings:
        raise ValueError('Effective configuration changed')
    write(frozen, settings)
    jobs = tasks(plan)
    if smoke:
        jobs = [j for j in jobs if j[-1] == plan['scale_windows'][0]]
    state.update(expected_fits=len(jobs), completed_fits=0, completed_stages=[])
    stamp = state['run_id']
    for stage in ('backbones','scale','representation'):
        for phase, name, days, window in jobs:
            if phase != stage:
                continue
            if sources() != state['sources']:
                raise ValueError('Code or plan changed')
            folder = group/name
            folder.mkdir(exist_ok=True)
            prefix = f'{days}d_{window}_{stamp}'
            status('running', stage=stage, active_model=name, history_days=days, window=window, epoch=0)
            if valid_marker(folder, prefix):
                message(f'REUSE {prefix} {name}')
            else:
                message(f'START {stage} {name} {days}d {window}')
                train(frame, origins[window], window, name, days, plan['models'][name],
                      settings, folder, prefix, lambda epoch: status('running', epoch=epoch))
                if not valid_marker(folder, prefix):
                    raise ValueError('Artifact validation failed')
            state['completed_fits'] += 1
            message(f'DONE {state["completed_fits"]}/{len(jobs)} {name} {days}d {window}')
            status('running', epoch=settings['epochs'])
        status('running', stage=stage+'_report', active_model=None, epoch=None)
        report(ROOT, group, settings, frame, origins, stage, jobs)
        state['completed_stages'].append(stage)
        status('running')
        message(f'STAGE DONE {stage}')
    verify()
    if sources() != state['sources'] or state['completed_fits'] != len(jobs):
        raise ValueError('Inconsistent final state')
    status('completed', stage='completed', final_report=str(group/'reports/representation'), finished_local=now())
    message('FINISHED ' + stamp)


def run(smoke=False, resume=None):
    plan = read(PLAN)
    stamp = resume or datetime.now(LOCAL).strftime('%Y%m%dT%H%M%S%z') + ('_smoke_' if smoke else '_systematic_') + uuid.uuid4().hex[:8]
    if Path(stamp).name != stamp or any(x in stamp for x in ('/', chr(92), ':', '..')):
        raise ValueError('Invalid ID')
    group = OUTPUT/stamp
    group.mkdir(parents=True, exist_ok=bool(resume))
    # Held for the entire process, including the predecessor wait. Windows
    # automatically releases this byte-range lock on an unexpected exit.
    import msvcrt
    lock = (OUTPUT/('smoke.lock' if smoke else 'queue.lock')).open('a+b')
    lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    path = group/'manifest.json'
    hashes = sources()
    versions = {n:importlib.metadata.version(n) for n in ('torch','pandas','numpy','matplotlib')}
    if resume:
        state = read(path)
        if (state['status'] == 'completed' or state['sources'] != hashes or state['versions'] != versions
                or state['smoke'] != smoke or state['run_id'] != stamp):
            raise ValueError('Incompatible resume or finished run')
        state.pop('error', None)
    else:
        state = dict(run_id=stamp, smoke=smoke, sources=hashes, versions=versions,
                     predecessor=plan['predecessor'], started_local=now(), completed_fits=0,
                     expected_fits=len(tasks(plan)), completed_stages=[])
        for name in hashes:
            target = group/'snapshot'/name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((ROOT/name).read_bytes())
    state['process_id'] = os.getpid()
    log = (group/f'console_{stamp}.log').open('a', encoding='utf-8', buffering=1)
    monitor = (group/f'monitor_{stamp}.jsonl').open('a', encoding='utf-8', buffering=1)
    last = [0.]
    def message(line):
        print(now(), line, file=log)
        print(now(), line, flush=True)
    def status(value, **kwargs):
        state.update(kwargs, status=value, updated_local=now())
        small = {k:v for k,v in state.items() if k not in ('sources','versions')}
        write(group/'progress.json', small)
        if kwargs.get('epoch') in (0,None,plan['epochs']) or value != 'running':
            write(path, state)
        if time.monotonic()-last[0] >= 60 or value in ('completed','failed'):
            monitor.write(json.dumps(dict(small, cpu_seconds=time.process_time())) + '\n')
            last[0] = time.monotonic()
    try:
        status('initializing')
        if not smoke:
            write(OUTPUT/'active.json', dict(run_id=stamp, group=str(group), predecessor=plan['predecessor']))
            message('Waiting for verified predecessor completion ' + stamp)
            while not ready(plan):
                _, progress = previous(plan)
                status('waiting', stage='predecessor', predecessor_status=progress['status'],
                       predecessor_fits=progress['completed_fits'])
                time.sleep(30)
            if hashes != sources():
                raise ValueError('Sources changed while queued')
            message('Verified 40 fits and full v2 report')
        status('running', stage='preflight')
        execute(plan, group, state, status, message, smoke)
    except Exception:
        status('failed', error=traceback.format_exc())
        message(state['error'])
        raise
    finally:
        monitor.close()
        log.close()
        lock.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--resume')
    args = parser.parse_args()
    if os.environ.get('PYTHONHASHSEED') != '42' or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise SystemExit('Use python -m systematic.launch')
    run(args.smoke, args.resume)
