"""Fixed, sequential capacity/periodic/factorial experiments and final diagnostics."""
import argparse
from copy import deepcopy
from datetime import datetime
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import threading
import time
import traceback
import uuid

import numpy as np
import pandas as pd
import torch

from baselines.cpu_experiment import LOCAL
from baselines.cpu_logging import plot_forecast,write_json
from baselines.run import load_inputs
from src.data_audit import digest,save_csv
from src.validation_protocol import evaluate_forecast
from .data import DeepData
from .models import build_model
from .run import code_hashes,verify_marker,seal
from .train import fit,predict,load_checkpoint
from .variants import effective_config
from .controlled_report import build_report,reference_records,validate_reference

ROOT=Path(__file__).resolve().parents[2]


def validate_plan(cfg):
    if (cfg['seed'],cfg['threads'],cfg['device'])!=(42,4,'cpu'):
        raise ValueError('Fixed seed42, CPU4 required')
    if cfg['optimizer']['max_epochs']!=300 or cfg['optimizer']['early_stopping'] is not False:
        raise ValueError('Exactly 300 epochs, no early stopping')
    if cfg.get('epoch_selection')!='fixed_epochs_no_search':raise ValueError('No epoch selection')
    declared=[name for stage in cfg['stages'] for name in stage['models']]
    if len(declared)!=len(set(declared)) or set(declared)!=set(cfg['models']):
        raise ValueError('Each model must be fitted exactly once, in one stage')
    if len(cfg['windows'])!=len(set(cfg['windows'])):raise ValueError('Duplicate windows')
    for name,spec in cfg['models'].items():
        current=effective_config(cfg,name)
        if current['optimizer']['max_epochs']!=300 or current['optimizer']['early_stopping']:
            raise ValueError('Invalid variant epoch policy')
        if (name in cfg['save_weights_for_models'])!=(spec['role']=='candidate'):
            raise ValueError('Only candidates save weights')
    return True


def process_alive(pid):
    if not pid:return False
    if os.name=='nt':
        import ctypes
        api=ctypes.WinDLL('kernel32',use_last_error=True)
        api.OpenProcess.restype=ctypes.c_void_p
        handle=api.OpenProcess(0x1000,False,int(pid))
        if not handle:return False
        try:
            code=ctypes.c_ulong()
            api.GetExitCodeProcess(ctypes.c_void_p(handle),ctypes.byref(code))
            return code.value==259
        finally:api.CloseHandle(ctypes.c_void_p(handle))
    try:os.kill(int(pid),0);return True
    except ProcessLookupError:return False


def run(config_path,smoke=False,resume=None,run_id=None,check=False):
    config_path=Path(config_path).resolve()
    cfg=json.loads(config_path.read_text(encoding='utf-8'));validate_plan(cfg)
    if os.environ.get('PYTHONHASHSEED')!='42' or os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise ValueError('Use baselines.deep.launch_controlled')
    cfg=deepcopy(cfg);cfg['mode']='smoke' if smoke else 'controlled_development'
    if smoke:
        cfg['windows']=cfg['windows'][:1];cfg['training']['history_days']=60
        cfg['optimizer'].update(max_epochs=3,schedule_epochs=3)
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    frame,all_windows,_,verify_inputs=load_inputs(ROOT,cfg)
    windows=all_windows.loc[all_windows.window_id.isin(cfg['windows'])].sort_values('origin')
    if len(windows)!=len(cfg['windows']) or not windows.role.eq('development').all():
        raise ValueError('Only predeclared development windows allowed')
    validate_reference(ROOT,cfg,windows)
    configs={name:effective_config(cfg,name) for name in cfg['models']}
    descriptions={}
    for name,current in configs.items():
        covariates=23 if current['training'].get('reference_features') else 20
        model=build_model(name,current['training']['context_days']*96,covariates,current['architecture'])
        descriptions[name]={'parameters':sum(p.numel() for p in model.parameters()),'role':cfg['models'][name]['role'],
                            'architecture':current['architecture'],'optimizer':current['optimizer'],'training':current['training']}
        del model
    if check:
        print(json.dumps({'expected_fits':len(windows)*len(configs),'stages':cfg['stages'],'variants':descriptions},indent=2));return
    if resume and run_id:raise ValueError('Use a new ID or resume, not both')
    stamp=resume or run_id or datetime.now(LOCAL).strftime('%Y%m%dT%H%M%S%z')+('_smoke_' if smoke else '_controlled_')+uuid.uuid4().hex[:8]
    if Path(stamp).name!=stamp or any(x in stamp for x in ['/','\\',':']):raise ValueError('Invalid run ID')
    base=(ROOT/cfg['output_root']).resolve();group=base/'_comparisons'/stamp
    if not base.is_relative_to(ROOT):raise ValueError('Output must stay in workspace')
    group.mkdir(parents=True,exist_ok=True)
    manifest_path=group/f'manifest_{stamp}.json';progress_path=group/f'progress_{stamp}.json'
    code=code_hashes();config_sha=digest(config_path)
    versions={name:importlib.metadata.version(name) for name in ['torch','numpy','pandas','matplotlib']}
    if resume:
        previous=json.loads(manifest_path.read_text(encoding='utf-8'))
        if process_alive(previous.get('process_id')):raise ValueError('The original worker is still alive; refusing duplicate training')
        if previous['code_sha256']!=code or previous['config_sha256']!=config_sha or previous['versions']!=versions or previous['configuration']!=cfg:
            raise ValueError('Resume requires exact code/config/environment')
        if previous['status']=='completed':raise ValueError('Run already complete')
    elif manifest_path.exists():raise ValueError('Run ID already exists')
    else:
        write_json(group/f'config_{stamp}.json',cfg);write_json(group/f'variant_settings_{stamp}.json',descriptions)
        save_csv(windows,group/f'windows_{stamp}.csv')
        for name in code:
            target=group/'source_snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((ROOT/name).read_bytes())
    m={'run_id':stamp,'status':'running','process_id':os.getpid(),'started_local':datetime.now(LOCAL).isoformat(),
       'configuration':cfg,'config_sha256':config_sha,'code_sha256':code,'versions':versions,'python':platform.python_version(),
       'expected_fits':len(windows)*len(configs),'completed_fits':0,'completed_stages':[],'failed':0,
       'experiment_classification':'development_smoke' if smoke else 'predeclared_controlled_development',
       'reference_run':cfg['reference_run'],'protocol_manifest_sha256':digest(ROOT/cfg['protocol_run']/'manifest.json')}
    write_json(manifest_path,m)
    console=(group/f'console_{stamp}.log').open('a',encoding='utf-8',buffering=1)
    monitor_file=(group/f'monitor_{stamp}.jsonl').open('a',encoding='utf-8',buffering=1)
    started=time.perf_counter();last_epoch=[started];state={};lock=threading.Lock();stop=threading.Event();completed=0
    def message(value):
        line=f'{datetime.now(LOCAL).isoformat(timespec="seconds")} {value}';console.write(line+'\n');print(line,flush=True)
    def status(stage,model=None,window=None,row=None):
        with lock:
            if row is not None:last_epoch[0]=time.perf_counter()
            state.update(run_id=stamp,status='running',stage=stage,active_model=model,window=window,
                         epoch=None if row is None else row['epoch'],completed_fits=completed,expected_fits=m['expected_fits'],
                         completed_stages=list(m['completed_stages']),process_id=os.getpid(),
                         elapsed_seconds=time.perf_counter()-started,updated_local=datetime.now(LOCAL).isoformat())
            write_json(progress_path,state)
    def monitor():
        while not stop.wait(60):
            with lock:
                entry=dict(state);entry.update(checked_local=datetime.now(LOCAL).isoformat(),
                    seconds_since_epoch=time.perf_counter()-last_epoch[0],process_cpu_seconds=time.process_time(),worker_alive=True)
            monitor_file.write(json.dumps(entry,ensure_ascii=False)+'\n')
    watcher=threading.Thread(target=monitor,name='training-monitor',daemon=True);watcher.start()
    cache={};completed_models=[]
    def data_for(current):
        key=json.dumps(current['training'],sort_keys=True)
        if key not in cache:cache[key]=DeepData(frame,current['training'])
        return cache[key]
    try:
        # A nonlearned weekly reference is a real additional control, not a trained model.
        reference_records(ROOT,cfg,stamp,group,frame,windows)
        for stage in cfg['stages']:
            message(f'STAGE {stage["id"]}');status(stage['id'])
            for name in stage['models']:
                current=configs[name];data=data_for(current);folder=base/name/stamp;folder.mkdir(parents=True,exist_ok=True)
                write_json(folder/f'effective_config_{stamp}.json',current)
                for window in windows.itertuples():
                    if code_hashes()!=code or digest(config_path)!=config_sha:raise ValueError('Frozen source/config changed')
                    prefix=f'outer_{window.window_id}_{stamp}'
                    if verify_marker(folder,prefix):
                        completed+=1;message(f'REUSE {completed}/{m["expected_fits"]} {name} {window.window_id}');continue
                    status(stage['id'],name,window.window_id)
                    message(f'START {name} {window.window_id} epochs={current["optimizer"]["max_epochs"]}')
                    rows,meta,trained=fit(name,data,window.origin,current,folder,prefix,
                        fixed_epochs=current['optimizer']['max_epochs'],evaluation_origin=window.origin,
                        progress=lambda row:status(stage['id'],name,window.window_id,row))
                    forecast,negative=predict(trained.model,data,window.origin,trained.transform)
                    reload_identical=None
                    if trained.checkpoint is not None:
                        model,transform,_=load_checkpoint(trained.checkpoint)
                        repeated,_=predict(model,data,window.origin,transform);np.testing.assert_array_equal(forecast,repeated)
                        reload_identical=True;del model
                    index=pd.date_range(window.origin,periods=960,freq='15min',name='timestamp')
                    actual=frame.load_kw.reindex(index);prediction=pd.Series(forecast,index=index)
                    score,daily=evaluate_forecast(actual,prediction)
                    score.update(model_id=name,window_id=window.window_id,origin=str(window.origin),seconds=meta['seconds'])
                    save_csv(pd.DataFrame({'model_id':name,'window_id':window.window_id,'timestamp':index,
                             'actual_load_kw':actual.to_numpy(),'predicted_load_kw':forecast}),folder/f'prediction_{prefix}.csv')
                    save_csv(daily,folder/f'extrema_{prefix}.csv')
                    write_json(folder/f'metrics_{prefix}.json',{'score':score,'fit':meta,'negative_before_clip':negative,'checkpoint_reload_identical':reload_identical})
                    plot_forecast(actual,prediction,folder/f'forecast_{prefix}.png',f'{name}: {window.window_id}')
                    if len(rows)!=current['optimizer']['max_epochs']:raise ValueError('Incomplete epoch history')
                    seal(folder,prefix);completed+=1
                    m['completed_fits']=completed;write_json(manifest_path,m)
                    message(f'DONE {completed}/{m["expected_fits"]} {name} {window.window_id} RMSE={score["RMSE"]:.2f}')
                    del trained
                completed_models.append(name)
            if code_hashes()!=code:raise ValueError('Source changed')
            status(stage['id']+'_report')
            report_dir=build_report(ROOT,cfg,stamp,frame,windows,completed_models,stage['id'])
            m['completed_stages'].append(stage['id']);m['latest_report']=str(report_dir)
            write_json(manifest_path,m);message(f'STAGE DONE {stage["id"]} report={report_dir}')
        verify_inputs();validate_reference(ROOT,cfg,windows)
        if code_hashes()!=code or digest(config_path)!=config_sha:raise ValueError('Frozen sources changed')
        m.update(status='completed',completed_fits=completed,finished_local=datetime.now(LOCAL).isoformat(),
                 elapsed_seconds=time.perf_counter()-started,final_report=str(report_dir),source_fingerprints_unchanged=True)
        write_json(manifest_path,m)
        write_json(progress_path,{k:m[k] for k in ['run_id','status','completed_fits','expected_fits','completed_stages','final_report','finished_local','process_id']})
        message(f'ALL FOUR STAGES COMPLETE {stamp} report={report_dir}')
    except Exception:
        detail=traceback.format_exc();message(detail)
        m.update(status='incomplete',failed=1,completed_fits=completed,error=detail);write_json(manifest_path,m)
        with lock:state.update(status='incomplete',error=detail,updated_local=datetime.now(LOCAL).isoformat());write_json(progress_path,state)
        raise
    finally:
        stop.set();watcher.join(timeout=2);monitor_file.close();console.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True);parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--check-config',action='store_true');parser.add_argument('--resume');parser.add_argument('--run-id')
    args=parser.parse_args();run(args.config,args.smoke,args.resume,args.run_id,args.check_config)
