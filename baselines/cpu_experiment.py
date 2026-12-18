"""Resumable fixed-parameter CPU development run with per-baseline timestamped logs."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import time
import traceback
import uuid
from datetime import datetime, timezone, timedelta

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_audit import digest, save_csv
from src.validation_protocol import evaluate_forecast, point_metrics, validate_score_population
from .features import BaselineData
from .models import MODEL_CATALOG
from .run import load_inputs
from .cpu_logging import FitLog, write_json, plot_fit, plot_forecast
from .cpu_models import train_logged

LOCAL = timezone(timedelta(hours=8))


def code_hashes():
    root = Path(__file__).resolve().parents[1]
    files = list(Path(__file__).parent.glob("*.py")) + [root/"src/validation_protocol.py", root/"src/data_audit.py"]
    return {p.relative_to(root).as_posix(): digest(p) for p in files}


def validate_config(cfg):
    if cfg["seed"] != 42 or cfg["threads"] != 4 or cfg["device"] != "cpu":
        raise ValueError("本轮固定seed42、CPU4线程")
    for name in ["lightgbm", "xgboost", "catboost"]:
        p = cfg["models"][name]
        rounds = p.get("n_estimators", p.get("iterations"))
        depth = p.get("max_depth", p.get("depth"))
        if rounds != 300 or depth != 6 or p["learning_rate"] != .03:
            raise ValueError("三个提升树共同预算须为300轮、学习率0.03、深度6")
    if cfg["selection_mode"] != "fixed_parameters_no_search_no_early_stopping":
        raise ValueError("当前运行器只支持预先固定参数，不进行搜索或早停")
    if set(cfg["models"]) & set(cfg["aliases"]) or any(v not in cfg["models"] for v in cfg["aliases"].values()):
        raise ValueError("别名必须指向真实模型，不能重复计为独立模型")
    if any(name not in MODEL_CATALOG for name in list(cfg["models"]) + list(cfg["aliases"])):
        raise ValueError("未知baseline")


def paths_for(base, name, stamp, window):
    folder = base/name/stamp
    folder.mkdir(parents=True, exist_ok=True)
    suffix = f"{window}_{stamp}"
    return {"folder": folder, "metrics": folder/f"metrics_{suffix}.json", "prediction": folder/f"prediction_{suffix}.csv",
            "daily": folder/f"extrema_{suffix}.csv", "success": folder/f"success_{suffix}.json"}


def task_valid(paths):
    if not paths["success"].exists(): return False
    marker = json.loads(paths["success"].read_text(encoding="utf-8"))
    return all((paths["folder"]/name).is_file() and digest(paths["folder"]/name)==sha for name,sha in marker["artifact_sha256"].items())


def summarize(base, group, cfg, stamp, windows):
    scores, predictions, days = [], [], []
    for name in cfg["models"]:
        for window in windows.window_id:
            p = paths_for(base, name, stamp, window)
            if task_valid(p):
                scores.append(json.loads(p["metrics"].read_text(encoding="utf-8"))["score"])
                prediction = pd.read_csv(p["prediction"])
                prediction["model_id"] = name
                predictions.append(prediction)
                day = pd.read_csv(p["daily"])
                day["model_id"] = name
                days.append(day)
    scores = pd.DataFrame(scores)
    if scores.empty: return None
    save_csv(scores, group/f"window_metrics_{stamp}.csv")
    expected = len(windows)*len(cfg["models"])
    if len(scores) != expected: return None
    validate_score_population(scores, windows.window_id)
    summary = scores.groupby("model_id").agg(mean_window_RMSE=("RMSE","mean"),mean_window_MAE=("MAE","mean"),
                mean_window_WAPE_pct=("WAPE_pct","mean"), mean_window_MAPE_pct=("MAPE_pct","mean"), worst_window_RMSE=("RMSE","max"))
    daily = pd.concat(days, ignore_index=True)
    extrema = daily.loc[daily.complete_actual_day].groupby("model_id")[["max_abs_error_kw","min_abs_error_kw","max_time_error_min","min_time_error_min"]].mean()
    extrema.columns = ["daily_max_MAE_kw","daily_min_MAE_kw","peak_time_MAE_min","valley_time_MAE_min"]
    summary = summary.join(extrema)
    prediction = pd.concat(predictions, ignore_index=True)
    for name,g in prediction.groupby("model_id"):
        pooled = point_metrics(g.actual_load_kw, g.predicted_load_kw)
        for metric in ["MAE","RMSE","WAPE_pct","MAPE_pct"]: summary.loc[name,"pooled_"+metric] = pooled[metric]
    summary = summary.sort_values(["mean_window_RMSE","mean_window_WAPE_pct"])
    save_csv(summary, group/f"summary_{stamp}.csv", index=True)
    reference = summary.loc["lightgbm"]
    guarded = summary.copy()
    names = ["mean_window_WAPE_pct","worst_window_RMSE","daily_max_MAE_kw","daily_min_MAE_kw","peak_time_MAE_min","valley_time_MAE_min"]
    guarded["lower_primary_RMSE"] = summary.mean_window_RMSE < reference.mean_window_RMSE-1e-9
    for metric in names: guarded["nonregression_"+metric] = summary[metric].notna() & summary[metric].le(reference[metric]+1e-9)
    guarded["passes_reference_checks"] = guarded.lower_primary_RMSE & guarded[["nonregression_"+m for m in names]].all(axis=1)
    save_csv(guarded, group/f"reference_checks_{stamp}.csv", index=True)
    fig,axes=plt.subplots(1,2,figsize=(14,5))
    ordered=summary.sort_values("mean_window_RMSE",ascending=False)
    axes[0].barh(ordered.index,ordered.mean_window_RMSE)
    axes[0].set(xlabel="Mean window RMSE (kW)", title="Fixed-parameter development baselines")
    for name,g in scores.groupby("model_id"):
        axes[1].plot(pd.to_datetime(g.origin),g.RMSE,marker=".",linewidth=.8,label=name)
    axes[1].set(ylabel="RMSE (kW)",title=f"All {len(windows)} predeclared development origins")
    axes[1].legend(fontsize=6,ncol=2)
    fig.autofmt_xdate();fig.tight_layout()
    fig.savefig(group/f"comparison_{stamp}.png",dpi=145);plt.close(fig)
    for name,g in scores.groupby("model_id"):
        folder=base/name/stamp
        save_csv(g,folder/f"window_metrics_{stamp}.csv")
        fig,axes=plt.subplots(1,2,figsize=(11,4))
        axes[0].plot(pd.to_datetime(g.origin),g.RMSE,marker=".",label="RMSE")
        axes[0].plot(pd.to_datetime(g.origin),g.MAE,marker=".",label="MAE")
        axes[0].set(ylabel="Error (kW)",title=name);axes[0].legend()
        axes[1].plot(pd.to_datetime(g.origin),g.WAPE_pct,marker=".")
        axes[1].set(ylabel="WAPE (%)",title="Regression error; not classification accuracy")
        fig.autofmt_xdate();fig.tight_layout();fig.savefig(folder/f"metrics_{stamp}.png",dpi=130);plt.close(fig)
    rows=["# CPU固定参数baseline开发实验", "",f"运行：`{stamp}`。seed42、CPU4线程；全部{len(windows)}个预先指定开发窗口，不包含末段核验或最终未知期。", "",
          f"这是固定配置的开发参考成绩，不是充分调参后的最终主要对比。三个提升树使用{cfg['models']['lightgbm'].get('n_estimators',300)}轮、学习率0.03、深度6；算法结构和特有参数仍不同。", "",
          "lightgbm_fixed与本轮lightgbm相同，别名目录保留引用，不重复列为独立对照。回归任务报告误差，不使用1−MAPE等数值冒充准确率。", "",
          "| 模型 | 平均窗口RMSE(kW) | 平均窗口WAPE(%) | 最差窗口RMSE(kW) |", "|---|---:|---:|---:|"]
    for name,r in summary.iterrows(): rows.append(f"| {name} | {r.mean_window_RMSE:.2f} | {r.mean_window_WAPE_pct:.3f} | {r.worst_window_RMSE:.2f} |")
    rows += ["",f"![比较](comparison_{stamp}.png)", "",
             "原始逐轮树模型曲线记录未截断预测的RMSE；最终评价使用统一非负截断后的960点预测，因此二者可能略有不同。开发曲线只作记录，没有早停、最佳轮次回滚或模型选择。",
             "规则和闭式Ridge没有逐轮loss；SARIMAX曲线是标准化目标的每网格点负对数似然，与树的kW RMSE不可直接比较。SARIMAX仅用训练X进行QR去除共线列，不按开发真值选变量。",
             f"详细指标与完整日峰谷见summary_{stamp}.csv；相对固定LightGBM参考的逐项约束见reference_checks_{stamp}.csv，不据本表自动冻结最终方法。",
             "各baseline独立目录保存逐窗口日志、CSV、图、参数与完成校验和。CPU固定seed支持相同环境复现，不承诺跨库版本和硬件逐位相同。"]
    (group/f"report_{stamp}.md").write_text("\n".join(rows)+"\n",encoding="utf-8")
    return summary


def run(config_path, resume=None, check_config=False,new_run_id=None):
    root=Path(__file__).resolve().parents[1]
    config_path=Path(config_path).resolve()
    cfg=json.loads(config_path.read_text(encoding="utf-8"));validate_config(cfg)
    if os.environ.get("PYTHONHASHSEED")!=str(cfg["seed"]) or os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise ValueError("请通过baselines.launch_cpu启动，确保进程启动前固定seed和CPU环境")
    random.seed(cfg["seed"]);np.random.seed(cfg["seed"])
    frame,all_windows,protocol,verify=load_inputs(root,cfg)
    windows=all_windows.loc[all_windows.role.eq("development")].sort_values("origin")
    if cfg.get("windows"):
        if cfg.get("experiment_scope")!="seasonal_development_pilot":raise ValueError("Subset runs must be explicitly declared as development pilots")
        if len(cfg["windows"])!=len(set(cfg["windows"])):raise ValueError("Declared pilot windows must be unique")
        windows=windows.loc[windows.window_id.isin(cfg["windows"])]
        if len(windows)!=len(set(cfg["windows"])):raise ValueError("Declared pilot windows missing or duplicated")
    elif len(windows)!=30: raise ValueError("完整实验必须覆盖全部30个开发窗口")
    versions={n:importlib.metadata.version(n) for n in ["numpy","pandas","scipy","scikit-learn","lightgbm","xgboost","catboost","statsmodels","matplotlib","threadpoolctl"]}
    config_sha=digest(config_path);code=code_hashes()
    protocol_sha=digest(root/cfg["protocol_run"]/"manifest.json")
    if check_config:
        print(json.dumps({"config":cfg,"outer_windows":len(windows),"actual_fits":len(windows)*len(cfg["models"]),"versions":versions},ensure_ascii=False,indent=2));return
    if resume and new_run_id:raise ValueError("Cannot combine resume and new run ID")
    stamp=resume or new_run_id or datetime.now(LOCAL).strftime("%Y%m%dT%H%M%S%z")+"_"+uuid.uuid4().hex[:8]
    if Path(stamp).name!=stamp or any(c in stamp for c in ["/","\\",":"]): raise ValueError("无效运行编号")
    base=(root/cfg["output_root"]).resolve()
    if base.is_relative_to((root/"数据").resolve()): raise ValueError("输出不能写入原始数据")
    group=base/"_comparisons"/stamp;group.mkdir(parents=True,exist_ok=True)
    manifest_path=group/f"manifest_{stamp}.json"
    if not resume and manifest_path.exists():raise ValueError("Run exists; use --resume")
    if resume:
        previous=json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous["config_sha256"]!=config_sha or previous["code_sha256"]!=code or previous["versions"]!=versions or previous["protocol_manifest_sha256"]!=protocol_sha:
            raise ValueError("恢复要求配置、代码、环境和协议均与原运行一致")
    else:
        write_json(group/f"config_{stamp}.json",cfg)
        save_csv(windows,group/f"windows_{stamp}.csv")
        snapshot=group/f"source_snapshot_{stamp}";snapshot.mkdir()
        for file in code:
            dest=snapshot/file;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((root/file).read_bytes())
    manifest={"run_id":stamp,"status":"running","config_sha256":config_sha,"code_sha256":code,"versions":versions,
              "protocol_manifest_sha256":protocol_sha,"seed":cfg["seed"],"threads":cfg["threads"],"device":"cpu",
              "process_id":os.getpid(),"models":list(cfg["models"]),"aliases":cfg["aliases"],"expected_tasks":len(windows)*len(cfg["models"]),
              "completed_tasks":0,"failed_tasks":0,"configuration":cfg,"started_local":datetime.now(LOCAL).isoformat(),
              "development_labels_usage":"metrics_only_no_early_stop_no_best_iteration_no_search"}
    write_json(manifest_path,manifest)
    status_path=group/f"progress_{stamp}.json"
    mainlog=(group/f"console_{stamp}.log").open("a",encoding="utf-8",buffering=1)
    def message(text):
        line=f"{datetime.now(LOCAL).isoformat(timespec='seconds')} {text}";print(line,flush=True);mainlog.write(line+"\n")
    data=BaselineData(frame,cfg["training"])
    failures=[];completed=0;started=time.perf_counter()
    for alias,canonical in cfg["aliases"].items():
        folder=base/alias/stamp;folder.mkdir(parents=True,exist_ok=True)
        write_json(folder/f"alias_{stamp}.json",{"model_id":alias,"alias_of":canonical,"independent_fit":False,"canonical_run":str(base/canonical/stamp),"reason":"本轮共同参数与固定参考完全相同，复用而不重复计数"})
    for window in windows.itertuples():
        for name,params in cfg["models"].items():
            p=paths_for(base,name,stamp,window.window_id)
            if task_valid(p):
                completed+=1;message(f"RESUME {completed}/{manifest['expected_tasks']} {name} {window.window_id}");continue
            write_json(status_path,{"status":"running","run_id":stamp,"active_model":name,"active_window":window.window_id,
                "completed":completed,"failed":len(failures),"expected":manifest["expected_tasks"],"elapsed_seconds":time.perf_counter()-started,
                "active_log":str(p["folder"]/f"fit_{window.window_id}_{stamp}.log"),"updated_local":datetime.now(LOCAL).isoformat()})
            log=FitLog(p["folder"],window.window_id,stamp,cfg["logging"]["iteration_log_interval"])
            message(f"START {name} {window.window_id}")
            try:
                with warnings_context(log):
                    prediction,meta=train_logged(name,data,window.origin,dict(params),cfg["seed"],cfg["threads"],log)
                actual=frame.load_kw.reindex(prediction.index)
                score,daily=evaluate_forecast(actual,prediction)
                score.update(model_id=name,window_id=window.window_id,origin=str(window.origin),seconds=meta["seconds"])
                log.message(f"FINAL METRICS {score}");log.close()
                if cfg["logging"]["save_loss_plots"]: plot_fit(log,name)
                if cfg["logging"]["save_prediction_plots"]: plot_forecast(actual,prediction,p["folder"]/f"forecast_{window.window_id}_{stamp}.png",f"{name}: {window.window_id}")
                save_csv(pd.DataFrame({"timestamp":prediction.index,"actual_load_kw":actual.to_numpy(),"predicted_load_kw":prediction.to_numpy()}),p["prediction"])
                save_csv(daily,p["daily"])
                write_json(p["metrics"],{"score":score,"fit":meta,"parameters":params,"config_sha256":config_sha,"seed":cfg["seed"],"device":"cpu"})
                artifact=[f for f in p["folder"].iterdir() if f.is_file() and f"{window.window_id}_{stamp}" in f.name and f!=p["success"]]
                write_json(p["success"],{"artifact_sha256":{f.name:digest(f) for f in artifact}})
                for alias,canonical in cfg["aliases"].items():
                    if canonical==name: write_json(base/alias/stamp/f"reference_{window.window_id}_{stamp}.json",{"alias_of":name,"canonical_metrics":str(p["metrics"]),"sha256":digest(p["metrics"]),"independent_fit":False})
                completed+=1;message(f"DONE {completed}/{manifest['expected_tasks']} {name} {window.window_id} RMSE={score['RMSE']:.2f} WAPE={score['WAPE_pct']:.3f}%")
            except Exception as exc:
                detail={"model_id":name,"window_id":window.window_id,"error":type(exc).__name__,"detail":str(exc),"traceback":traceback.format_exc()}
                if not log.text.closed: log.message(detail["traceback"]);log.close()
                if log.curve_path.exists(): plot_fit(log,name)
                failures.append(detail);write_json(p["folder"]/f"failure_{window.window_id}_{stamp}.json",detail)
                message(f"FAILED {name} {window.window_id}: {type(exc).__name__}: {exc}")
            manifest.update(completed_tasks=completed,failed_tasks=len(failures),elapsed_seconds=time.perf_counter()-started)
            write_json(manifest_path,manifest)
            write_json(group/f"failures_{stamp}.json",failures)
    verify()
    if digest(config_path)!=config_sha or code_hashes()!=code: raise RuntimeError("运行期间代码或配置改变，禁止作为同一实验汇总")
    summary=summarize(base,group,cfg,stamp,windows)
    complete=completed==manifest["expected_tasks"] and not failures and summary is not None
    manifest.update(status="completed" if complete else "incomplete",completed_tasks=completed,failed_tasks=len(failures),
                    elapsed_seconds=time.perf_counter()-started,source_hashes_unchanged=True,finished_local=datetime.now(LOCAL).isoformat())
    write_json(manifest_path,manifest)
    write_json(status_path,{"status":manifest["status"],"completed":completed,"failed":len(failures),"expected":manifest["expected_tasks"],"run_id":stamp,"updated_local":datetime.now(LOCAL).isoformat()})
    message(f"FINISH {manifest['status']} {group}");mainlog.close()
    if not complete: raise RuntimeError(f"运行存在失败或缺失，不生成完整排名，详见{group}")
    return group


class warnings_context:
    def __init__(self,log): self.log=log
    def __enter__(self):
        import warnings
        self.context=warnings.catch_warnings(record=True);self.caught=self.context.__enter__();warnings.simplefilter("always")
    def __exit__(self,*args):
        self.context.__exit__(*args)
        for warning in self.caught:self.log.message(f"WARNING {type(warning.message).__name__}: {warning.message}")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--resume")
    parser.add_argument("--run-id")
    parser.add_argument("--check-config",action="store_true")
    args=parser.parse_args();run(args.config,args.resume,args.check_config,args.run_id)
