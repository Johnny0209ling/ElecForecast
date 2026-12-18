"""Predeclared seasonal CPU pilot with user-fixed epochs and final checkpoints."""
import argparse
from datetime import datetime
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import time
import traceback
import uuid

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from baselines.cpu_logging import plot_forecast, write_json
from baselines.run import load_inputs
from src.data_audit import digest, save_csv
from src.validation_protocol import evaluate_forecast, point_metrics, validate_score_population
from baselines.cpu_experiment import LOCAL
from .data import DeepData
from .train import fit, load_checkpoint, predict
from .variants import effective_config
from .models import build_model

ROOT=Path(__file__).resolve().parents[2]


def code_hashes():
    files=list(Path(__file__).parent.glob("*.py"))
    files += [ROOT/p for p in ["baselines/__init__.py","baselines/features.py","baselines/run.py","baselines/cpu_logging.py",
                               "baselines/cpu_experiment.py","src/validation_protocol.py","src/data_audit.py"]]
    return {p.relative_to(ROOT).as_posix():digest(p) for p in files}


def verify_marker(folder,prefix):
    marker=folder/f"success_{prefix}.json"
    if not marker.exists():return False
    record=json.loads(marker.read_text(encoding="utf-8"))
    return bool(record["artifact_sha256"]) and all((folder/p).is_file() and digest(folder/p)==sha for p,sha in record["artifact_sha256"].items())


def seal(folder,prefix):
    artifacts=[p for p in folder.iterdir() if p.is_file() and p.name.endswith(f"{prefix}"+p.suffix) and not p.name.startswith("success_")]
    write_json(folder/f"success_{prefix}.json",{"artifact_sha256":{p.name:digest(p) for p in artifacts}})


def report(group,base,stamp,cfg,windows):
    records=[];daily_rows=[];strata_rows=[];costs=[]
    for name in cfg["models"]:
        folder=base/name/stamp
        for window in windows.window_id:
            prefix=f"outer_{window}_{stamp}"
            if not verify_marker(folder,prefix):
                raise ValueError("All predeclared model/window tasks must succeed before summary")
            value=json.loads((folder/f"metrics_{prefix}.json").read_text(encoding="utf-8"))
            records.append(value["score"])
            daily=pd.read_csv(folder/f"extrema_{prefix}.csv");daily["model_id"]=name;daily_rows.append(daily)
            strata_rows.append(pd.read_csv(folder/f"strata_{prefix}.csv"))
        for p in folder.glob(f"metadata_*_{stamp}.json"):
            meta=json.loads(p.read_text(encoding="utf-8"))
            costs.append({"model_id":name,"file":p.name,**{k:meta[k] for k in ["epochs","optimizer_steps","seconds","parameters"]}})
    scores=pd.DataFrame(records)
    validate_score_population(scores,windows.window_id)
    save_csv(scores,group/f"window_metrics_{stamp}.csv")
    save_csv(pd.concat(strata_rows,ignore_index=True),group/f"stratified_metrics_{stamp}.csv")
    cost=pd.DataFrame(costs);save_csv(cost,group/f"training_cost_{stamp}.csv")
    summary=scores.groupby("model_id").agg(mean_window_RMSE=("RMSE","mean"),mean_window_MAE=("MAE","mean"),
          mean_window_WAPE_pct=("WAPE_pct","mean"),worst_window_RMSE=("RMSE","max"))
    daily=pd.concat(daily_rows,ignore_index=True)
    extremes=daily.loc[daily.complete_actual_day].groupby("model_id")[["max_abs_error_kw","min_abs_error_kw","max_time_error_min","min_time_error_min"]].mean()
    extremes.columns=["daily_max_MAE_kw","daily_min_MAE_kw","peak_time_MAE_min","valley_time_MAE_min"]
    summary=summary.join(extremes).join(cost.groupby("model_id").agg(total_fitting_seconds=("seconds","sum"),optimizer_steps=("optimizer_steps","sum"),parameters=("parameters","max")))
    summary=summary.sort_values("mean_window_RMSE")
    summary["RMSE_improvement_vs_original_TiDE_pct"]=(summary.loc["tide_small","mean_window_RMSE"]-summary.mean_window_RMSE)/summary.loc["tide_small","mean_window_RMSE"]*100
    if "tide_small_stable" in summary.index:
        summary["RMSE_improvement_vs_stable_TiDE_pct"]=(summary.loc["tide_small_stable","mean_window_RMSE"]-summary.mean_window_RMSE)/summary.loc["tide_small_stable","mean_window_RMSE"]*100
    save_csv(summary,group/f"summary_{stamp}.csv",index=True)
    reference=ROOT/cfg["reference_run"]
    old_stamp=reference.name
    refs=[]
    for window in windows.window_id:
        old_folder=reference.parent.parent/"lightgbm"/old_stamp
        # reference path: <base>/_comparisons/<stamp> -> <base>/lightgbm/<stamp>
        p=old_folder/f"metrics_{window}_{old_stamp}.json"
        marker=json.loads((old_folder/f"success_{window}_{old_stamp}.json").read_text(encoding="utf-8"))
        if digest(p)!=marker["artifact_sha256"][p.name]:raise ValueError("Reference metrics changed")
        score=json.loads(p.read_text(encoding="utf-8"))["score"]
        if score["truth_signature"]!=scores.loc[scores.window_id.eq(window),"truth_signature"].iloc[0]:
            raise ValueError("Reference truth population mismatch")
        refs.append(score)
    refs=pd.DataFrame(refs)
    save_csv(refs,group/f"matched_lightgbm_reference_{stamp}.csv")
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for name,g in scores.groupby("model_id"):
        axes[0].plot(pd.to_datetime(g.origin),g.RMSE,marker="o",label=name)
    axes[0].plot(pd.to_datetime(refs.origin),refs.RMSE,marker="o",linestyle="--",label="Existing LightGBM (context only)")
    axes[0].set(ylabel="RMSE (kW)",title="Four predeclared seasonal development origins")
    axes[0].legend(fontsize=7)
    summary[["daily_max_MAE_kw","daily_min_MAE_kw"]].plot.bar(ax=axes[1],rot=15)
    axes[1].set(ylabel="MAE (kW)",title="Extrema of the same predicted curves")
    fig.autofmt_xdate();fig.tight_layout();fig.savefig(group/f"comparison_{stamp}.png",dpi=140);plt.close(fig)
    a,b=summary.loc["tide_small"],summary.loc["tide_event_extrema"]
    delta=(a.mean_window_RMSE-b.mean_window_RMSE)/a.mean_window_RMSE*100
    text=["# TiDE与工单/极值候选：CPU可行性实验", "",f"运行 `{stamp}`；seed42，CPU4线程。模式：{cfg['mode']}。", "",
          "本项目按TiDE论文第4节自行实现小型网络：协变量残差投影、展平编码、960步解码、逐点时间解码和全局线性残差；不是下载的预训练模型或作者原版实现认证。标量输出不做LayerNorm，避免信号退化。",
          "各版本设置在训练前固定，详见config及逐模型effective_config。原始/稳定配方两组对照保持相应输入一致；周期参照版额外使用合法历史周参照和近期水平，紧凑版再改变映射容量及极值权重/日程。这些是累积开发版本，不将差异当作单模块消融证据。未来工单在标准版中也可见，没有持续区间或固定状态倍数。", "",
          "## 结果", "", "| 模型 | 平均窗口RMSE(kW) | 平均WAPE(%) | 日最大MAE(kW) | 日最小MAE(kW) | 拟合总秒数 |", "|---|---:|---:|---:|---:|---:|"]
    for name,r in summary.iterrows():
        text.append(f"| {name} | {r.mean_window_RMSE:.2f} | {r.mean_window_WAPE_pct:.3f} | {r.daily_max_MAE_kw:.2f} | {r.daily_min_MAE_kw:.2f} | {r.total_fitting_seconds:.1f} |")
    text += ["",f"候选相对标准骨干的平均窗口RMSE变化：{delta:+.2f}%（正值表示改善）。这不是显著性检验或模块贡献证明。",
             f"相同窗口上旧LightGBM平均RMSE为{refs.RMSE.mean():.2f} kW；该参考采用不同训练样本组织，仅作背景参照，不将差值全部归因于网络架构。", "",f"![比较](comparison_{stamp}.png)", "",
             "## 训练与边界", "",
             "历史原始上下文14天，输出10天；训练标签最长365天，每日一个起点。周期版本另读取起点前四周同槽中位数及近期7天水平，不将额外信息带来的收益全部归因于网络结构。原始零值和工单低谷保持原记录，参照不机械规定状态效应。重叠样本按目标点/完整日出现次数倒数加权；最新不足10天窗口保留已观测目标，其余掩码。",
             "缩放只拟合相应训练截止前历史；输入缺失只用各样本起点之前前向填补及必要的历史中位数。未来负荷和未来缺失标记不作为输入。",
          "本轮使用训练前固定的epoch数，不早停、不按曲线最低误差选轮数。每epoch在同一外层窗口记录RMSE/MAE/WAPE，仅供诊断，不参与梯度、轮数或最终权重选择；只为我们的候选方法保存最后一轮权重、优化器状态、结构和缩放参数，baseline只保留日志、配置、预测与指标。",
             "损失在训练标准化尺度计算；日极值仅完整96点日参与。最终960点统一非负截断，完整日峰谷与时刻用同一曲线和既定评价规则提取。",
          "保存逐epoch标准化组合损失、各分项、训练RMSE及外层预测误差。曲线同时保留原始输出RMSE与非负截断后的RMSE，便于与旧树日志对齐口径；最终汇总统一使用截断后的预测。配置、源码和依赖指纹均保存；候选方法另存权重并重载核对预测，标准TiDE不保存权重。", "",
             "## 结论范围", "",
             "这是四个预先固定季节窗口、单seed的小规模开发测试。尚未执行完整30窗口主要比较、TSMixerx备选比较、多seed、充分调参、消融、末段核验或最终未知期预测。不能由本次实验宣称模块单独有效或方法普遍优越。",
             "任务代码只读取已脱敏对齐特征，不输出人员记录。缺少业务资料的事项继续按已采用项目假设处理。"]
    if cfg["mode"]=="smoke":text.insert(2,"**执行检查：缩短历史和轮数，不能用本次分数判断精度。**")
    (group/f"report_{stamp}.md").write_text("\n".join(text)+"\n",encoding="utf-8")
    return summary


def run(config_path,mode,resume=None,check=False,new_run_id=None):
    config_path=Path(config_path).resolve();cfg=json.loads(config_path.read_text(encoding="utf-8"))
    cfg["mode"]=mode
    if cfg.get("epoch_selection")!="fixed_epochs_no_search" or cfg["optimizer"].get("early_stopping") is not False:
        raise ValueError("Use config_fixed_300.json: user requires fixed epochs and no early stopping/epoch selection")
    if cfg["optimizer"]["max_epochs"]!=300:raise ValueError("Scientific runs must be fixed at 300 epochs")
    if mode=="smoke":
        cfg["windows"]=cfg["windows"][:1]
        cfg["training"]["history_days"]=60
        cfg["optimizer"]["max_epochs"]=3
    if cfg["device"]!="cpu" or cfg["seed"]!=42 or cfg["threads"]!=4:
        raise ValueError("Current pilot fixed to CPU4 and seed42")
    if os.environ.get("PYTHONHASHSEED")!="42" or os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise ValueError("Use baselines.deep.launch for process-start environment")
    torch.set_num_threads(cfg["threads"]);torch.set_num_interop_threads(1)
    frame,all_windows,protocol,verify=load_inputs(ROOT,cfg)
    windows=all_windows.loc[all_windows.window_id.isin(cfg["windows"])].sort_values("origin")
    if len(windows)!=len(cfg["windows"]) or not windows.role.eq("development").all():raise ValueError("Only the predeclared development windows are allowed")
    code=code_hashes();config_sha=digest(config_path)
    versions={name:importlib.metadata.version(name) for name in ["torch","numpy","pandas","matplotlib"]}
    expected=len(windows)*len(cfg["models"])
    configurations={name:effective_config(cfg,name) for name in cfg["models"]}
    data_cache={}
    def variant_data(name):
        conf=configurations[name]
        key=json.dumps(conf["training"],sort_keys=True)
        if key not in data_cache:data_cache[key]=DeepData(frame,conf["training"])
        return data_cache[key]
    descriptions={}
    for name,conf in configurations.items():
        current=variant_data(name)
        model=build_model(name,current.context,len(current.columns),conf["architecture"])
        descriptions[name]={"parameters":sum(p.numel() for p in model.parameters()),"role":conf["models"][name].get("role","legacy"),
            "learning_rate":conf["optimizer"]["learning_rate"],"scheduler":conf["optimizer"].get("scheduler","constant"),
            "reference_features":conf["training"].get("reference_features",False),"weights_saved":name in cfg.get("save_weights_for_models",[])}
        del model
    if check:
        print(json.dumps({"configuration":cfg,"outer_tasks":len(windows)*len(cfg["models"]),"total_fits":expected,"variants":descriptions,"versions":versions},ensure_ascii=False,indent=2));return
    if resume and new_run_id:raise ValueError("Cannot combine resume and a fresh run ID")
    stamp=resume or new_run_id or datetime.now(LOCAL).strftime("%Y%m%dT%H%M%S%z")+"_"+mode+"_"+uuid.uuid4().hex[:8]
    if Path(stamp).name!=stamp or any(c in stamp for c in ["/","\\",":"]):raise ValueError("Invalid run ID")
    base=(ROOT/cfg["output_root"]).resolve();group=base/"_comparisons"/stamp;group.mkdir(parents=True,exist_ok=True)
    manifest_path=group/f"manifest_{stamp}.json"
    if not resume and manifest_path.exists():raise ValueError("Run already exists; use --resume")
    if resume:
        previous=json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous["code_sha256"]!=code or previous["config_sha256"]!=config_sha or previous["versions"]!=versions or previous["configuration"]!=cfg:
            raise ValueError("Resume requires unchanged code/configuration/environment")
    else:
        save_csv(windows,group/f"windows_{stamp}.csv");write_json(group/f"config_{stamp}.json",cfg)
        write_json(group/f"variant_settings_{stamp}.json",descriptions)
        snapshot=group/f"source_snapshot_{stamp}"
        for file in code:
            p=snapshot/file;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((ROOT/file).read_bytes())
    started=time.perf_counter();completed=0;outer_completed=0
    m={"run_id":stamp,"status":"running","process_id":os.getpid(),"configuration":cfg,"config_sha256":config_sha,
       "code_sha256":code,"versions":versions,"python":platform.python_version(),"protocol_manifest_sha256":digest(ROOT/cfg["protocol_run"]/"manifest.json"),
       "started_local":datetime.now(LOCAL).isoformat(),"expected_fits":expected,"completed_fits":0,"expected_outer_tasks":len(windows)*len(cfg["models"]),"completed_outer_tasks":0,"failed":0}
    write_json(manifest_path,m)
    console=(group/f"console_{stamp}.log").open("a",encoding="utf-8",buffering=1)
    def message(value):
        line=f"{datetime.now(LOCAL).isoformat(timespec='seconds')} {value}";console.write(line+"\n");print(line,flush=True)
    def status(name,stage,window,row=None):
        write_json(group/f"progress_{stamp}.json",{"run_id":stamp,"status":"running","active_model":name,"stage":stage,"window":window,
              "epoch":None if row is None else row["epoch"],"completed_fits":completed,"expected_fits":expected,
              "completed_outer_tasks":outer_completed,"expected_outer_tasks":m["expected_outer_tasks"],
              "elapsed_seconds":time.perf_counter()-started,"updated_local":datetime.now(LOCAL).isoformat()})
    def task(name,origin,window,stage,epochs=None):
        nonlocal completed
        folder=base/name/stamp;folder.mkdir(parents=True,exist_ok=True)
        current_cfg=configurations[name];data=variant_data(name)
        write_json(folder/f"effective_config_{stamp}.json",current_cfg)
        prefix=f"{stage}_{window}_{stamp}"
        if verify_marker(folder,prefix):
            rows=pd.read_csv(folder/f"loss_{prefix}.csv").to_dict("records")
            completed+=1;message(f"RESUME {completed}/{expected} {name} {stage} {window}")
            artifact=folder/f"model_{prefix}.pt"
            return rows,json.loads((folder/f"metadata_{prefix}.json").read_text(encoding="utf-8")),artifact if artifact.exists() else None
        status(name,stage,window);message(f"START {name} {stage} {window} fixed_epochs={epochs}")
        rows,meta,trained=fit(name,data,origin,current_cfg,folder,prefix,fixed_epochs=epochs,
                                 progress=lambda row:status(name,stage,window,row),evaluation_origin=origin)
        if stage=="outer":
            model,transform=trained.model,trained.transform
            forecast,negatives=predict(model,data,origin,transform)
            reload_verified=None
            if trained.checkpoint is not None:
                reloaded,again,_=load_checkpoint(trained.checkpoint)
                repeated,_=predict(reloaded,data,origin,again)
                np.testing.assert_array_equal(forecast,repeated)
                reload_verified=True
            idx=pd.date_range(origin,periods=960,freq="15min",name="timestamp")
            actual=frame.load_kw.reindex(idx)
            prediction=pd.Series(forecast,index=idx,name="predicted_load_kw")
            score,daily=evaluate_forecast(actual,prediction)
            score.update(model_id=name,window_id=window,origin=str(origin),seconds=meta["seconds"])
            save_csv(pd.DataFrame({"model_id":name,"window_id":window,"timestamp":idx,"actual_load_kw":actual.to_numpy(),"predicted_load_kw":forecast}),folder/f"prediction_{prefix}.csv")
            save_csv(daily,folder/f"extrema_{prefix}.csv")
            write_json(folder/f"metrics_{prefix}.json",{"score":score,"fit":meta,"negative_before_clip":negatives,"checkpoint_reload_identical":reload_verified})
            plot_forecast(actual,prediction,folder/f"forecast_{prefix}.png",f"{name}: {window}")
            states=frame.state.reindex(idx).fillna("no_record")
            strata=[]
            for state in states.unique():
                keep=states.eq(state).to_numpy()
                strata.append({"model_id":name,"window_id":window,"state":state,**point_metrics(actual.to_numpy()[keep],forecast[keep])})
            save_csv(pd.DataFrame(strata),folder/f"strata_{prefix}.csv")
            message(f"SCORE {name} {window} RMSE={score['RMSE']:.2f} WAPE={score['WAPE_pct']:.3f}% epochs={epochs}")
        seal(folder,prefix);completed+=1
        m.update(completed_fits=completed,elapsed_seconds=time.perf_counter()-started);write_json(manifest_path,m)
        message(f"DONE {completed}/{expected} {name} {stage} {window} epochs={meta['epochs']} seconds={meta['seconds']:.1f}")
        return rows,meta,trained.checkpoint
    try:
        for window in windows.itertuples():
            for name in cfg["models"]:
                epochs=cfg["optimizer"]["max_epochs"]
                selection={"rule":"fixed_before_training_no_search","selected_epoch":epochs,"automatic_selection":False,
                           "outer_window":window.window_id,"model_id":name,"inner_windows":[]}
                folder=base/name/stamp
                folder.mkdir(parents=True,exist_ok=True)
                write_json(folder/f"selection_{window.window_id}_{stamp}.json",selection)
                message(f"FIXED {name} {window.window_id} epochs={epochs} early_stopping=False")
                task(name,window.origin,window.window_id,"outer",epochs);outer_completed+=1
                m.update(completed_outer_tasks=outer_completed);write_json(manifest_path,m)
        verify()
        if code_hashes()!=code or digest(config_path)!=config_sha:raise ValueError("Code/configuration changed during run")
        summary=report(group,base,stamp,cfg,windows)
        m.update(status="completed",completed_fits=completed,completed_outer_tasks=outer_completed,failed=0,
                 elapsed_seconds=time.perf_counter()-started,finished_local=datetime.now(LOCAL).isoformat(),source_fingerprints_unchanged=True)
        write_json(manifest_path,m)
        write_json(group/f"progress_{stamp}.json",{"run_id":stamp,"status":"completed","completed_fits":completed,"expected_fits":expected,
                 "completed_outer_tasks":outer_completed,"expected_outer_tasks":m["expected_outer_tasks"],"failed":0,"updated_local":datetime.now(LOCAL).isoformat()})
        message(f"FINISH completed {group}");print(summary.to_string(),flush=True)
    except Exception:
        detail=traceback.format_exc();message(detail)
        write_json(group/f"failure_{stamp}.json",{"traceback":detail})
        m.update(status="incomplete",failed=1,completed_fits=completed,completed_outer_tasks=outer_completed)
        write_json(manifest_path,m)
        write_json(group/f"progress_{stamp}.json",{"run_id":stamp,"status":"incomplete","completed_fits":completed,"expected_fits":expected,"failed":1})
        raise
    finally:
        console.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--mode",choices=["smoke","pilot"],default="pilot")
    parser.add_argument("--resume")
    parser.add_argument("--run-id")
    parser.add_argument("--check-config",action="store_true")
    args=parser.parse_args();run(args.config,args.mode,args.resume,args.check_config,args.run_id)
