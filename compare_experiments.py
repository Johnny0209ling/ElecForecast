"""Compare recorded forecasting experiments, following compare_experiments03's layout.

Run from any directory with the project Python environment. This script never trains.
Classification accuracy is intentionally not fabricated for a regression task.
"""
# %% 1. Configuration and focused experiment discovery
import argparse
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import sys
import uuid

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

from baselines.cpu_logging import write_json
from src.data_audit import digest, save_csv
from src.validation_protocol import point_metrics, validate_score_population

ROOT=Path(__file__).resolve().parent
ORDER=["seasonal_day","seasonal_week","multiweek_mean","ridge","sarimax_fourier",
       "lightgbm","xgboost","catboost","tide_small","tide_event_extrema"]
COLORS={name:plt.get_cmap("tab10")(i) for i,name in enumerate(ORDER)}
COLORS.update(tide_small_stable="#003f5c",tide_event_extrema_stable="#7a5195",
              tide_event_extrema_periodic="#ef5675",tide_event_extrema_compact="#ffa600")
BOOSTERS={"lightgbm","xgboost","catboost"}


@dataclass
class Run:
    family: str
    folder: Path
    manifest: dict

    @property
    def run_id(self):return self.manifest["run_id"]
    @property
    def config(self):return self.manifest["configuration"]
    @property
    def seed(self):return self.config["seed"]
    @property
    def models(self):return list(self.config["models"])
    @property
    def protocol(self):return self.manifest["protocol_manifest_sha256"]
    @property
    def started(self):return self.manifest.get("started_local",self.run_id)
    @property
    def smoke(self):return self.config.get("mode")=="smoke" or "_smoke_" in self.run_id
    @property
    def eligible(self):return self.manifest.get("status")=="completed" and not self.smoke
    @property
    def base(self):return self.folder.parent.parent


def discover(root,family):
    runs=[]
    directory=Path(root)/"_comparisons"
    if not directory.exists():return runs
    for folder in sorted(directory.iterdir()):
        if not folder.is_dir():continue
        path=folder/f"manifest_{folder.name}.json"
        if not path.exists():continue
        value=json.loads(path.read_text(encoding="utf-8"))
        if value.get("run_id")!=folder.name or "configuration" not in value:
            raise ValueError(f"Invalid experiment manifest: {path}")
        runs.append(Run(family,folder,value))
    return runs


def select_runs(runs,baseline_id=None,deep_id=None):
    def eligible(family,requested):
        candidates=[r for r in runs if r.family==family and r.eligible]
        if requested:
            candidates=[r for r in candidates if requested in [r.run_id,str(r.folder),str(r.folder.resolve())]]
        if not candidates:raise ValueError(f"No completed non-smoke {family} run matches {requested!r}")
        return sorted(candidates,key=lambda r:(r.started,r.run_id),reverse=True)
    baselines,deep=eligible("baseline",baseline_id),eligible("deep",deep_id)
    for neural in deep:
        for baseline in baselines:
            if neural.protocol==baseline.protocol and neural.seed==baseline.seed:
                return baseline,neural
    raise ValueError("Selected families must share protocol fingerprint and seed; choose compatible run IDs")


class Inputs:
    def __init__(self):self.hashes={}
    def remember(self,path):
        path=Path(path).resolve();sha=digest(path)
        if str(path) in self.hashes and self.hashes[str(path)]!=sha:raise ValueError(f"Input changed: {path}")
        self.hashes[str(path)]=sha
        return path
    def json(self,path):return json.loads(self.remember(path).read_text(encoding="utf-8"))
    def csv(self,path):return pd.read_csv(self.remember(path))
    def artifact(self,run,model,prefix,path):
        folder=run.base/model/run.run_id
        marker=self.json(folder/f"success_{prefix}.json")
        path=self.remember(path)
        if marker["artifact_sha256"].get(path.name)!=self.hashes[str(path)]:
            raise ValueError(f"Unverified task artifact: {path}")
        return path
    def verify(self):
        if any(digest(Path(p))!=sha for p,sha in self.hashes.items()):raise ValueError("Inputs changed during analysis")


def common_windows(runs,inputs):
    sets=[];tables=[]
    for run in runs:
        inputs.remember(run.folder/f"manifest_{run.run_id}.json")
        w=inputs.csv(run.folder/f"windows_{run.run_id}.csv")
        if w.window_id.duplicated().any() or not w.role.eq("development").all():raise ValueError("Expected unique development windows")
        sets.append(set(w.window_id));tables.append(w)
    common=set.intersection(*sets)
    if not common:raise ValueError("No common development origins")
    canonical=tables[0].set_index("window_id")
    for table in tables[1:]:
        other=table.set_index("window_id")
        if any(pd.Timestamp(canonical.loc[w,"origin"])!=pd.Timestamp(other.loc[w,"origin"]) for w in common):raise ValueError("Window origins differ")
    return canonical.loc[sorted(common)].reset_index(),sets


# %% 2. Load final results and real per-step histories (CSV, not text guessing)
def prefix_for(run,window,stage="outer"):
    return f"{window}_{run.run_id}" if run.family=="baseline" else f"{stage}_{window}_{run.run_id}"


def load_results(runs,windows,inputs):
    scores=[];predictions=[];days=[];availability=[];aliases=[];curves=[]
    def load_curve(run,model,window,parent,stage,panel):
        folder=run.base/model/run.run_id;prefix=prefix_for(run,window,stage)
        path=folder/f"loss_{prefix}.csv"
        if not path.exists():return False
        inputs.artifact(run,model,prefix,path)
        data=inputs.csv(path)
        step_col="iteration" if "iteration" in data else "epoch"
        steps=data[step_col].astype(int)
        if not np.array_equal(data[step_col].to_numpy(),steps.to_numpy()) or steps.tolist()!=list(range(1,len(data)+1)):raise ValueError(f"Gapped or duplicate training steps: {path}")
        if run.family=="baseline":
            mapping={"training_RMSE":"train_rmse_kw","evaluation_RMSE":"development_rmse_kw","optimizer_NLL":"negative_loglik_per_grid_point"}
            unit="optimizer_iteration" if model=="sarimax_fourier" else "boosting_round"
            split="outer_development"
        else:
            mapping={"training_RMSE":"train_point_RMSE_kw","evaluation_RMSE":"validation_RMSE_kw"}
            unit="epoch";split="inner_validation" if stage=="inner" else "outer_training_only"
            if stage=="outer" and run.config.get("evaluation_logging")=="outer_after_each_epoch_diagnostic_only":
                mapping.update(evaluation_RMSE="outer_raw_RMSE_kw",evaluation_post_clip_RMSE="outer_RMSE_kw")
                split="outer_development"
        required=["optimizer_NLL"] if model=="sarimax_fourier" else ["training_RMSE","evaluation_RMSE"] if run.family=="baseline" or stage=="inner" or split=="outer_development" else ["training_RMSE"]
        if any(mapping[key] not in data or data[mapping[key]].isna().all() for key in required):
            raise ValueError(f"Required metric not recorded: {path}")
        for metric,column in mapping.items():
            if column not in data or data[column].isna().all():continue
            if data[column].isna().any() or not np.isfinite(data[column]).all():raise ValueError(f"Incomplete metric curve: {path} {column}")
            metric_panel="sarimax_optimizer" if metric=="optimizer_NLL" else panel
            curves.append(pd.DataFrame({"family":run.family,"run_id":run.run_id,"seed":run.seed,"model_id":model,
                "panel":metric_panel,"stage":stage,"evaluation_split":split,"window_id":window,"parent_window_id":parent,
                "step_unit":unit,"step":steps,"metric":metric,"value":data[column],"elapsed_seconds":data.elapsed_seconds,
                "definition":"post_clip_validation_RMSE" if metric=="evaluation_post_clip_RMSE" or run.family=="deep" and stage=="inner" and metric=="evaluation_RMSE" else
                             "overlap_weighted_raw_training_RMSE" if run.family=="deep" else
                             "standardized_target_NLL_per_grid_point" if metric=="optimizer_NLL" else "raw_output_RMSE",
                "source":str(path)}))
        return True
    for run in runs:
        for alias,canonical in run.config.get("aliases",{}).items():
            aliases.append({"run_id":run.run_id,"alias":alias,"canonical_model":canonical,"independent_model":False})
        for model in run.models:
            iterative=model in BOOSTERS or model=="sarimax_fourier" or run.family=="deep"
            fixed_outer=run.family=="deep" and run.config.get("evaluation_logging")=="outer_after_each_epoch_diagnostic_only"
            availability.append({"model_id":model,"family":run.family,"run_id":run.run_id,
                "iterative":iterative,"outer_per_step_evaluation":model in BOOSTERS or fixed_outer,
                "inner_per_epoch_evaluation":run.family=="deep" and not fixed_outer,
                "note":"No iterative training: final results only" if not iterative else
                       "Likelihood curve only, not per-iteration forecasting RMSE" if model=="sarimax_fourier" else
                       "Fixed epochs; outer performance recorded every epoch; no early stopping or best-epoch selection" if fixed_outer else
                       "Outer training RMSE and inner validation RMSE; outer per-epoch performance not recorded" if run.family=="deep" else
                       "Training and outer development raw-output RMSE each boosting round"})
            for window in windows.window_id:
                folder=run.base/model/run.run_id;prefix=prefix_for(run,window)
                metric_path=folder/f"metrics_{prefix}.json"
                inputs.artifact(run,model,prefix,metric_path)
                value=inputs.json(metric_path);score=value["score"]
                if score["model_id"]!=model or score["window_id"]!=window:raise ValueError("Score identity mismatch")
                scores.append({**score,"family":run.family,"run_id":run.run_id,"seed":run.seed})
                p=folder/f"prediction_{prefix}.csv";inputs.artifact(run,model,prefix,p)
                prediction=inputs.csv(p)
                origin=pd.Timestamp(score["origin"])
                if len(prediction)!=960 or not pd.DatetimeIndex(pd.to_datetime(prediction.timestamp)).equals(pd.date_range(origin,periods=960,freq="15min")):
                    raise ValueError("Prediction timestamp grid mismatch")
                recomputed=point_metrics(prediction.actual_load_kw,prediction.predicted_load_kw)
                if not np.isclose(recomputed["RMSE"],score["RMSE"],rtol=1e-10):raise ValueError("Recorded final score differs from prediction")
                prediction["model_id"]=model;prediction["window_id"]=window
                predictions.append(prediction)
                p=folder/f"extrema_{prefix}.csv";inputs.artifact(run,model,prefix,p)
                day=inputs.csv(p);day["model_id"]=model;days.append(day)
                if run.family=="deep":
                    loaded=load_curve(run,model,window,window,"outer","deep_outer" if fixed_outer else "deep_outer_training")
                    if not loaded:raise ValueError("Missing outer training curve")
                    selection=inputs.json(folder/f"selection_{window}_{run.run_id}.json")
                    for inner in selection["inner_windows"]:
                        if not load_curve(run,model,inner,window,"inner","deep_inner"):
                            raise ValueError("Missing inner validation history")
                elif iterative:
                    if not load_curve(run,model,window,window,"outer","tree_outer"):
                        raise ValueError("Missing iterative baseline history")
    scores=pd.DataFrame(scores)
    validate_score_population(scores,windows.window_id)
    prediction=pd.concat(predictions,ignore_index=True)
    for window,g in prediction.groupby("window_id"):
        truth=None
        for _,part in g.groupby("model_id"):
            actual=part.actual_load_kw.to_numpy()
            if truth is None:truth=actual
            elif not np.array_equal(truth,actual,equal_nan=True):raise ValueError("Models have different truth masks or values")
    return scores,prediction,pd.concat(days,ignore_index=True),pd.concat(curves,ignore_index=True),pd.DataFrame(availability),pd.DataFrame(aliases)


def with_unified_outer(curves):
    """Combine only genuinely recorded same-split RMSE, never inner validation."""
    eligible=curves.loc[curves.stage.eq("outer")&curves.evaluation_split.eq("outer_development")&curves.metric.eq("evaluation_RMSE")].copy()
    if set(eligible.family)!={"baseline","deep"}:return curves
    eligible["native_step_unit"]=eligible.step_unit
    eligible["step_unit"]="boosting_round_or_epoch"
    eligible["panel"]="all_models_outer_evaluation"
    return pd.concat([curves,eligible],ignore_index=True)


# %% 3. Fixed-window averaging, coverage and phase summaries
def aggregate_panel(records):
    """A fixed population and shared prefix; never forward-fill stopped models."""
    if records.empty:return pd.DataFrame()
    all_windows=set(records.window_id)
    matrices={}
    for (model,metric),g in records.groupby(["model_id","metric"]):
        if g.duplicated(["window_id","step"]).any():raise ValueError("Duplicate model/window/step")
        if set(g.window_id)!=all_windows:raise ValueError("Missing required curve window")
        matrix=g.pivot(index="step",columns="window_id",values="value").reindex(columns=sorted(all_windows))
        matrices[model,metric]=matrix
    last_common=min(int(matrix.index[matrix.notna().all(axis=1)].max()) for matrix in matrices.values())
    expected_prefix=list(range(1,last_common+1))
    if any(not matrix.reindex(expected_prefix).notna().all().all() for matrix in matrices.values()):raise ValueError("Training curve does not have a shared contiguous prefix")
    rows=[]
    for (model,metric),matrix in matrices.items():
        for step,row in matrix.iterrows():
            count=int(row.notna().sum());full=count==len(all_windows)
            paired=full and step<=last_common
            values=row.dropna().to_numpy()
            rows.append({"panel":records.panel.iloc[0],"model_id":model,"metric":metric,"step":int(step),
                "step_unit":records.step_unit.iloc[0],"available_windows":count,"required_windows":len(all_windows),
                "complete_population":full,"paired_common_prefix":paired,"last_common_step":last_common,
                "mean":float(values.mean()) if paired else np.nan,
                "std_across_windows":float(values.std(ddof=1)) if paired and len(values)>1 else 0. if paired else np.nan,
                "median":float(np.median(values)) if paired else np.nan,
                "q25":float(np.quantile(values,.25)) if paired else np.nan,
                "q75":float(np.quantile(values,.75)) if paired else np.nan})
    return pd.DataFrame(rows)


def summarize_final(scores,predictions,days):
    summary=scores.groupby("model_id").agg(mean_window_RMSE=("RMSE","mean"),mean_window_MAE=("MAE","mean"),
        mean_window_WAPE_pct=("WAPE_pct","mean"),worst_window_RMSE=("RMSE","max"),window_count=("window_id","nunique"),
        outer_fitting_seconds=("seconds","sum"),seed=("seed","first"),family=("family","first"),run_id=("run_id","first"))
    complete=days.loc[days.complete_actual_day]
    extreme=complete.groupby("model_id")[["max_abs_error_kw","min_abs_error_kw","max_time_error_min","min_time_error_min"]].mean()
    extreme.columns=["daily_max_MAE_kw","daily_min_MAE_kw","peak_time_MAE_min","valley_time_MAE_min"]
    summary=summary.join(extreme)
    for model,g in predictions.groupby("model_id"):
        pooled=point_metrics(g.actual_load_kw,g.predicted_load_kw)
        for metric in ["RMSE","MAE","WAPE_pct","MAPE_pct"]:summary.loc[model,"pooled_"+metric]=pooled[metric]
    summary=summary.sort_values(["mean_window_RMSE","mean_window_WAPE_pct"])
    summary["descriptive_development_rank"]=np.arange(1,len(summary)+1)
    return summary


def phase_summaries(aggregate):
    summaries=[];phases=[]
    for (panel,model,metric),g in aggregate.groupby(["panel","model_id","metric"]):
        g=g.loc[g.paired_common_prefix].sort_values("step")
        best=g.loc[g["mean"].idxmin()]
        summaries.append({"panel":panel,"model_id":model,"metric":metric,"common_steps":len(g),
            "diagnostic_min_mean":best["mean"],"diagnostic_min_step":int(best.step),"last_common_mean":g["mean"].iloc[-1],
            "last10_mean":g["mean"].tail(10).mean(),"last20_mean":g["mean"].tail(20).mean(),
            "window_count":int(g.required_windows.iloc[0]),"for_final_model_selection":False})
        bounds=[(1,10),(11,30),(31,50),(51,100),(101,200),(201,300),(301,500),(501,1000)]
        for start,end in bounds:
            part=g.loc[g.step.between(start,end)]
            phases.append({"panel":panel,"model_id":model,"metric":metric,"phase_start":start,"phase_end":end,
                "observed_steps":len(part),"required_steps":end-start+1,"phase_complete":len(part)==end-start+1,
                "phase_mean":float(part["mean"].mean()) if len(part)==end-start+1 else np.nan,
                "for_final_model_selection":False})
    return pd.DataFrame(summaries),pd.DataFrame(phases)


# %% 4. Figures and multipage PDF, with evaluation populations kept separate
def make_plots(out,summary,scores,curves,aggregate,smooth,dpi):
    images=[]
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],"axes.unicode_minus":False})
    with PdfPages(out/"experiment_comparison.pdf") as pdf:
        def save(fig,name):
            fig.tight_layout();fig.savefig(out/name,dpi=dpi);pdf.savefig(fig);plt.close(fig);images.append(name)
        fig,axes=plt.subplots(1,2,figsize=(14,6))
        ordered=summary.sort_values("mean_window_RMSE",ascending=False)
        axes[0].barh(ordered.index,ordered.mean_window_RMSE,color=[COLORS.get(n,"gray") for n in ordered.index])
        axes[0].set(xlabel="Mean window RMSE (kW), lower is better",title=f"Final forecasts: same {int(summary.window_count.iloc[0])} outer windows")
        axes[1].barh(ordered.index,ordered.mean_window_WAPE_pct,color=[COLORS.get(n,"gray") for n in ordered.index])
        axes[1].set(xlabel="Mean window WAPE (%)",title="All independent baselines + backbone + candidate")
        save(fig,"final_all_methods.png")
        unified=aggregate.loc[aggregate.panel.eq("all_models_outer_evaluation")&aggregate.paired_common_prefix]
        if not unified.empty:
            fig,ax=plt.subplots(figsize=(12,6))
            for model,g in unified.groupby("model_id"):
                g=g.sort_values("step")
                ax.plot(g.step,g["mean"],color=COLORS.get(model,"gray"),label=model)
                ax.fill_between(g.step,(g["mean"]-g.std_across_windows).clip(lower=0),g["mean"]+g.std_across_windows,color=COLORS.get(model,"gray"),alpha=.1)
            for model,row in summary.loc[~summary.index.isin(unified.model_id.unique())].iterrows():
                ax.axhline(row.mean_window_RMSE,color=COLORS.get(model,"gray"),linestyle="--",linewidth=1,label=model+" (final-score reference)")
            ax.set(xlabel="Training step (trees: boosting round; neural: epoch)",ylabel="Mean outer RMSE (kW)",
                   title="Same outer windows: real per-step curves + explicitly static final-score references")
            ax.legend(fontsize=7,ncol=2);ax.grid(alpha=.2)
            fig.text(.5,.01,"Solid curves: raw-output RMSE; dashed references: final post-clip scores. Step units do not imply equal computation.",ha="center",fontsize=8)
            save(fig,"all_methods_outer_curves.png")
        for panel,title,xlabel in [("tree_outer","Trees: outer development, fixed window population","Boosting round"),
                                   ("deep_inner","Deep models: inner validation, fixed window population","Epoch"),
                                   ("deep_outer","Deep models: fixed epochs, outer evaluation only","Epoch"),
                                   ("deep_outer_training","Deep models: outer fitting TRAINING ONLY","Epoch")]:
            part=aggregate.loc[aggregate.panel.eq(panel)&aggregate.paired_common_prefix]
            if part.empty:continue
            roles=[r for r in ["training_RMSE","evaluation_RMSE"] if r in set(part.metric)]
            fig,axes=plt.subplots(1,len(roles),figsize=(7*len(roles),4.7),squeeze=False)
            for ax,role in zip(axes[0],roles):
                for model,g in part.loc[part.metric.eq(role)].groupby("model_id"):
                    g=g.sort_values("step")
                    mean=g["mean"].rolling(smooth,min_periods=1).mean()
                    spread=g.std_across_windows.rolling(smooth,min_periods=1).mean()
                    ax.plot(g.step,mean,color=COLORS.get(model,"gray"),label=f"{model} (n={g.required_windows.iloc[0]})")
                    ax.fill_between(g.step,(mean-spread).clip(lower=0),mean+spread,color=COLORS.get(model,"gray"),alpha=.13)
                ax.set(xlabel=xlabel,ylabel="RMSE (kW)",title=role.replace("_"," "))
                ax.grid(alpha=.2);ax.legend(fontsize=8)
            fig.suptitle(title+f"\nBand: +/-1 SD across windows, not a confidence interval; smoothing={smooth}",fontsize=11)
            save(fig,panel+".png")
        for panel,metric,name,title in [("deep_outer_training","training_RMSE","deep_outer_each_window.png","Deep models: recorded training curves, no outer validation curve"),
                                         ("sarimax_optimizer","optimizer_NLL","sarimax_each_window.png","SARIMAX optimizer objective; not forecasting RMSE")]:
            part=curves.loc[curves.panel.eq(panel)&curves.metric.eq(metric)]
            windows=sorted(part.window_id.unique())
            if not windows:continue
            ncols=min(2,len(windows));nrows=(len(windows)+ncols-1)//ncols
            fig,axes=plt.subplots(nrows,ncols,figsize=(7*ncols,3.7*nrows),squeeze=False)
            for ax,window in zip(axes.flat,windows):
                for model,g in part.loc[part.window_id.eq(window)].groupby("model_id"):
                    ax.plot(g.step,g.value,label=model,color=COLORS.get(model,"gray"))
                ax.set(title=window,xlabel="Epoch" if panel.startswith("deep") else "Optimizer iteration",
                       ylabel="Training RMSE (kW)" if metric=="training_RMSE" else "NLL / grid point (standardized target)")
                ax.legend(fontsize=8);ax.grid(alpha=.2)
            for ax in list(axes.flat)[len(windows):]:ax.set_visible(False)
            fig.suptitle(title,fontsize=11);save(fig,name)
        fig,ax=plt.subplots(figsize=(12,5))
        for model,g in scores.groupby("model_id"):
            ax.plot(pd.to_datetime(g.origin),g.RMSE,marker="o",color=COLORS.get(model,"gray"),label=model)
        ax.set(ylabel="Final RMSE (kW)",title="Final performance on each common outer origin")
        ax.legend(fontsize=7,ncol=2);ax.grid(alpha=.2);fig.autofmt_xdate();save(fig,"final_each_window.png")
    return images


# %% 5. Export tables, report and exact analysis provenance
def run(args):
    runs=discover(args.baseline_root,"baseline")+discover(args.deep_root,"deep")
    inventory=pd.DataFrame([{"family":r.family,"run_id":r.run_id,"status":r.manifest.get("status"),"mode":r.config.get("mode","fixed"),
        "seed":r.seed,"eligible":r.eligible,"started":r.started,"models":",".join(r.models),"folder":str(r.folder)} for r in runs])
    if args.list:
        print(inventory.to_string(index=False));return
    selected=select_runs(runs,args.baseline_run,args.deep_run)
    inputs=Inputs();windows,source_sets=common_windows(selected,inputs)
    scores,predictions,days,curves,availability,aliases=load_results(selected,windows,inputs)
    curves=with_unified_outer(curves)
    summary=summarize_final(scores,predictions,days)
    aggregated=[]
    for panel,g in curves.loc[~curves.panel.eq("sarimax_optimizer")].groupby("panel"):
        aggregated.append(aggregate_panel(g))
    aggregate=pd.concat(aggregated,ignore_index=True)
    trajectory,phases=phase_summaries(aggregate)
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%dT%H%M%S%z")+"_"+uuid.uuid4().hex[:8]
    out=Path(args.output_root).resolve()/stamp;out.mkdir(parents=True)
    for name,df,index in [("all_runs.csv",inventory,False),("common_windows.csv",windows,False),("final_window_metrics.csv",scores,False),
         ("final_summary.csv",summary,True),("curve_records.csv",curves,False),("aggregate_curves.csv",aggregate,False),
         ("curve_summary_diagnostic_only.csv",trajectory,False),("phase_means_diagnostic_only.csv",phases,False),
         ("metric_availability.csv",availability,False),("aliases_not_independent.csv",aliases,False)]:
        save_csv(df,out/name,index=index)
    selection={"rule":"latest completed non-smoke compatible families, not best performance", "common_windows":windows.window_id.tolist(),
       "sources":[{"family":r.family,"run_id":r.run_id,"manifest":str(r.folder/f"manifest_{r.run_id}.json"),"seed":r.seed,
                   "source_window_count":len(source_sets[i]),"configuration":r.config} for i,r in enumerate(selected)]}
    write_json(out/"selected_runs.json",selection)
    images=make_plots(out,summary,scores,curves,aggregate,args.smooth,args.dpi)
    common=aggregate.groupby("panel").agg(common_steps=("last_common_step","first"),required_windows=("required_windows","first"))
    lines=["# 电力负荷预测实验对比", "",f"分析编号：`{stamp}`。仿照compare_experiments03.ipynb的发现→分组→指标→阶段统计→曲线→诊断→导出结构，未执行其联邦学习代码。", "",
       f"共{len(summary)}个独立方法，全部使用共同{len(windows)}个外层开发窗口。来源按最新完整且协议/seed一致选择，不按最好分数挑运行；精确来源见selected_runs.json。原始baseline有{len(source_sets[0])}窗，深度实验有{len(source_sets[1])}窗。本次仅取交集，不把30窗和4窗成绩混报。", "",
       "## 平均方式", "",
       "主曲线先计算各窗口自己的RMSE，再对固定同一组窗口等权取算术平均：mean_RMSE(r)=sum(RMSE_window(r))/K，与项目主评价一致。", "",
       "另列合并有效点RMSE：sqrt(sum(n_window*RMSE_window^2)/sum(n_window))。它与RMSE算术平均不同，不混用。最终汇总统一使用960点预测的非负截断结果。", "",
       "阴影表示窗口间标准差，不是多seed置信区间。平滑仅影响图，不影响CSV、最终指标或阶段统计。不同时间窗口的训练误差与验证误差分别汇总，不能混合。", "",
       "## 最终共同窗口比较", "", "| 模型 | 平均窗口RMSE(kW) | 平均窗口WAPE(%) | 合并点RMSE(kW) |", "|---|---:|---:|---:|"]
    for model,row in summary.iterrows():lines.append(f"| {model} | {row.mean_window_RMSE:.2f} | {row.mean_window_WAPE_pct:.3f} | {row.pooled_RMSE:.2f} |")
    lines += ["", "lightgbm_fixed与本轮lightgbm相同，别名表保留引用，不重复算独立对照。规则/Ridge没有逐轮训练，不伪造曲线。", "",
       "规则、树和网络的输入表达、样本组织、选轮数策略仍有差别；本表为当前配置的共同窗口开发描述，不表示仅算法一个变量改变，也不替代充分调参后的30窗主要实验。排名不触发自动选模型。", "",
       "## 逐轮曲线的可比范围", "",
       "| 分组 | 固定窗口数 | 所有方法/窗口共同已记录轮数 |", "|---|---:|---:|"]
    for panel,row in common.iterrows():lines.append(f"| {panel} | {int(row.required_windows)} | 1—{int(row.common_steps)} |")
    fixed_outer=selected[1].config.get("evaluation_logging")=="outer_after_each_epoch_diagnostic_only"
    deep_curve_note="新固定轮数运行已逐epoch记录相同外层窗口的RMSE，可与树模型已有外层日志合并到all_methods_outer_curves.png；实线统一采用原始输出RMSE，另保留截断后RMSE。静态虚线明确标为最终分数参照，不冒充逐轮训练。" if fixed_outer else "树模型曲线来自外层开发窗口、未截断原始输出；TiDE逐epoch验证曲线来自更早的内层窗口、预测已统一截断。两者评价日期和处理不同，因此本批历史日志分别成图。"
    deep_missing_note="本轮为固定epoch、无早停、无最佳轮次选择；每epoch外层评价仅记录，不控制训练或最终权重选择。" if fixed_outer else "本批旧TiDE外层日志只有训练RMSE，没有逐epoch外层预测误差；最终checkpoint不能恢复此前每个epoch的外层成绩。本脚本不补造。新默认训练配置已增加逐epoch外层评价，运行完成后会自动生成同图对比。"
    lines += ["", "树模型曲线来自外层开发窗口、未截断原始输出；TiDE逐epoch验证曲线来自更早的内层窗口、预测已统一截断。两者评价日期和处理不同，因此分别成图，不伪造同一条acc/验证曲线。", "",
       "TiDE外层日志只有训练RMSE，没有逐epoch外层预测误差；最终checkpoint不能恢复此前每个epoch的外层成绩，本脚本不补造、不插值、不用最终分数画成训练曲线。要获得这类曲线，需要后续训练时额外记录，且不能用外层成绩早停或选轮数。", "",
       "SARIMAX只记录标准化目标的负对数似然，单独画优化曲线，与预测RMSE分开。提升树一轮增加树，神经网络一个epoch遍历训练样本，两种横轴不代表同等计算预算。", "",
       "早停后不延用最后值、不补齐到300；主平均曲线严格使用所有方法、所有固定窗口都有真实记录的共同前缀。aggregate_curves.csv同时导出每轮可用窗口数与固定应有窗口数，超出共同范围的均值留空，防止窗口集合变化造成假改善。完整单窗外层训练曲线另存，仍保留各自真实长度。", "",
       "## 阶段统计与缺失指标", "",
       "阶段均值、曲线最小值和末10/20步均值仅用于诊断，不作为最终预测分数，也不按测试曲线最小值选择运行。不完整阶段的phase_mean留空，observed_steps/required_steps明确覆盖；逐轮记录只有RMSE，不能由RMSE推算WAPE或分类准确率。", "",
       "本任务为回归，未定义分类accuracy。最终表报告MAE/RMSE/WAPE/MAPE和峰谷误差；不将1-MAPE或1-WAPE冒充acc。文件metric_availability.csv列出每方法实际有哪些日志。", "",
       "## 图表", ""]
    lines=[deep_curve_note if line.startswith("树模型曲线来自外层开发窗口") else deep_missing_note if line.startswith("TiDE外层日志只有训练RMSE") else line for line in lines]
    for file in images:lines += [f"![{file}]({file})", ""]
    lines += ["## 复现", "", "```powershell", ".\\.venv-baselines\\Scripts\\python.exe compare_experiments.py", "# 查看所有发现的运行，不生成比较", ".\\.venv-baselines\\Scripts\\python.exe compare_experiments.py --list", "# 固定来源，避免未来新增日志后默认切换", f".\\.venv-baselines\\Scripts\\python.exe compare_experiments.py --baseline-run {selected[0].run_id} --deep-run {selected[1].run_id}", "```", "",
       "CSV保存未平滑数值；PNG与多页experiment_comparison.pdf可独立查看。此脚本只分析已有日志，不训练、不访问未知测试标签、不覆盖原实验。"]
    (out/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    (out/"compare_experiments_source.py").write_bytes(Path(__file__).read_bytes())
    inputs.verify()
    outputs={p.name:digest(p) for p in out.iterdir() if p.is_file()}
    write_json(out/"manifest.json",{"status":"completed","analysis_id":stamp,"script_sha256":digest(Path(__file__)),
        "input_sha256":inputs.hashes,"outputs_sha256":outputs,"selection":selection,"smooth_window":args.smooth,"dpi":args.dpi,
        "no_training":True,"no_best_run_cherry_picking":True,"fixed_common_window_population":True})
    print(f"Saved comparison: {out}")
    print(summary[["mean_window_RMSE","mean_window_WAPE_pct","window_count"]].to_string())
    print("Common curve coverage:\n"+common.to_string())
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root",type=Path,default=ROOT/"outputs/baseline_experiments")
    parser.add_argument("--deep-root",type=Path,default=ROOT/"outputs/backbone_pilot")
    parser.add_argument("--baseline-run")
    parser.add_argument("--deep-run")
    parser.add_argument("--output-root",type=Path,default=ROOT/"outputs/experiment_comparison")
    parser.add_argument("--smooth",type=int,default=1,help="Plot-only trailing moving average; CSVs remain raw")
    parser.add_argument("--dpi",type=int,default=160)
    parser.add_argument("--list",action="store_true",help="List discovered runs without selecting by performance")
    args=parser.parse_args()
    if args.smooth<1 or args.dpi<50:parser.error("--smooth must be >=1 and --dpi >=50")
    run(args)
