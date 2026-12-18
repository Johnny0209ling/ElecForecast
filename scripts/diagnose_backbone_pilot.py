"""Audit saved TiDE pilot outputs and checkpoints; no fitting or model ablation."""
from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"]=""
for key in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"]:
    os.environ[key]="4"
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from baselines.deep.data import DeepData
from baselines.deep.train import load_checkpoint,predict,select_epoch,set_seed
from baselines.run import load_inputs
from baselines.cpu_logging import write_json
from src.data_audit import digest,save_csv
from src.validation_protocol import point_metrics


def measures(g):
    actual=g.actual_load_kw.to_numpy(dtype=float)
    predicted=g.predicted_load_kw.to_numpy(dtype=float)
    ok=np.isfinite(actual)
    a,p=actual[ok],predicted[ok]
    errors=p-a
    metrics=point_metrics(actual,predicted)
    return {**metrics,"bias_kw":float(errors.mean()),"SSE":float(np.square(errors).sum()),"points":len(errors)}


def diagnose(stamp):
    set_seed(42,4)
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],"axes.unicode_minus":False})
    pilot=ROOT/"outputs/backbone_pilot"
    source=pilot/"_comparisons"/stamp
    m=json.loads((source/f"manifest_{stamp}.json").read_text(encoding="utf-8"))
    if m["status"]!="completed":raise ValueError("Only completed pilot may be diagnosed")
    cfg=m["configuration"]
    if any(digest(ROOT/p)!=sha for p,sha in m["code_sha256"].items()):raise ValueError("Pilot training code changed")
    frame,_,_,verify=load_inputs(ROOT,cfg)
    windows=pd.read_csv(source/f"windows_{stamp}.csv")
    now=datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%dT%H%M%S%z")
    out=ROOT/"outputs/backbone_diagnostics"/now
    out.mkdir(parents=True)
    data=DeepData(frame,cfg["training"])
    fit_count=0
    for name in cfg["models"]:
        folder=pilot/name/stamp
        for marker in folder.glob("success_*.json"):
            hashes=json.loads(marker.read_text(encoding="utf-8"))["artifact_sha256"]
            if not hashes or any(digest(folder/p)!=sha for p,sha in hashes.items()):raise ValueError("Fit artifact changed")
            fit_count+=1
    if fit_count!=24:raise ValueError("Expected all original fits")
    all_rows=[];training=[];selection_rows=[];daily=[];components=[];parameters=[];dataset_checks=[];training_states=[]
    curve_lookup={}
    for window in windows.itertuples():
        origin=pd.Timestamp(window.origin)
        ds=data.dataset(origin)
        coverage=np.zeros(len(frame))
        for (sample_origin,pos,mask,complete),sample in zip(ds.samples,ds.tensors):
            ids=pos+np.arange(960)
            if np.any(mask & ((ids>=ds.cutoff_position) | ~np.isfinite(data.raw[ids]))):raise ValueError("Future or imputed label entered supervision")
            coverage[ids]+=sample[6].numpy()
        used=coverage>0
        if not np.allclose(coverage[used],1,atol=1e-6):raise ValueError("Overlap weighting is inconsistent")
        dataset_checks.append({"window":window.window_id,**ds.metadata,"sum_of_point_weights":float(coverage.sum()),"supervision_boundary_passed":True})
        ref_group=ROOT/cfg["reference_run"]
        ref_stamp=ref_group.name
        paths={name:pilot/name/stamp/f"prediction_outer_{window.window_id}_{stamp}.csv" for name in cfg["models"]}
        paths["lightgbm_reference"]=ref_group.parent.parent/"lightgbm"/ref_stamp/f"prediction_{window.window_id}_{ref_stamp}.csv"
        truth=None
        for name,path in paths.items():
            g=pd.read_csv(path,parse_dates=["timestamp"])
            if len(g)!=960 or not pd.DatetimeIndex(g.timestamp).equals(pd.date_range(origin,periods=960,freq="15min")):raise ValueError("Output grid mismatch")
            g["model_id"]=name;g["window_id"]=window.window_id
            values=g.actual_load_kw.to_numpy()
            if truth is None:truth=values.copy()
            elif not np.array_equal(values,truth,equal_nan=True):raise ValueError("Different truth populations")
            actual_from_audit=frame.load_kw.reindex(g.timestamp).to_numpy()
            if not np.allclose(values,actual_from_audit,equal_nan=True,rtol=0,atol=1e-7):raise ValueError("Output truth differs from audited observations")
            if not np.isfinite(g.predicted_load_kw).all() or g.predicted_load_kw.lt(0).any():raise ValueError("Invalid prediction")
            lookup=frame.reindex(g.timestamp)
            g["state"]=lookup.state.fillna("no_record").to_numpy()
            g["has_order"]=lookup.has_order_record.to_numpy()
            g["horizon_day"]=(g.timestamp.dt.normalize()-origin).dt.days+1
            g["minute"]=g.timestamp.dt.minute
            g["hour"]=g.timestamp.dt.hour
            g["date"]=g.timestamp.dt.normalize()
            g["load_group"]=np.where(g.actual_load_kw.eq(0),"zero",np.where(g.actual_load_kw.lt(100000),"positive_below_100000","at_least_100000"))
            all_rows.append(g)
            for date,d in g.groupby("date"):
                if len(d)!=96 or d.actual_load_kw.isna().any():continue
                err=d.predicted_load_kw.to_numpy()-d.actual_load_kw.to_numpy()
                pmax,pmin=d.predicted_load_kw.idxmax(),d.predicted_load_kw.idxmin()
                amax,amin=d.actual_load_kw.idxmax(),d.actual_load_kw.idxmin()
                no=d.loc[d.state.eq("no_record")]
                nrerr=no.predicted_load_kw.to_numpy()-no.actual_load_kw.to_numpy()
                daily.append({"model_id":name,"window_id":window.window_id,"date":str(date),
                    "actual_mean":float(d.actual_load_kw.mean()),"predicted_mean":float(d.predicted_load_kw.mean()),
                    "bias_kw":float(err.mean()),"SSE":float(np.square(err).sum()),"level_SSE":float(len(err)*err.mean()**2),
                    "shape_SSE":float(np.square(err-err.mean()).sum()),
                    "no_record_bias_kw":float(nrerr.mean()),"no_record_SSE":float(np.square(nrerr).sum()),
                    "no_record_level_SSE":float(len(nrerr)*nrerr.mean()**2),
                    "pred_min":float(d.predicted_load_kw.min()),"actual_min":float(d.actual_load_kw.min()),
                    "min_abs_error_kw":float(abs(d.predicted_load_kw.min()-d.actual_load_kw.min())),
                    "min_time_error_min":float(abs((g.loc[pmin,"timestamp"]-g.loc[amin,"timestamp"]).total_seconds())/60),
                    "max_abs_error_kw":float(abs(d.predicted_load_kw.max()-d.actual_load_kw.max())),
                    "max_time_error_min":float(abs((g.loc[pmax,"timestamp"]-g.loc[amax,"timestamp"]).total_seconds())/60)})
            if name=="lightgbm_reference":continue
            folder=pilot/name/stamp
            prefix=f"outer_{window.window_id}_{stamp}"
            model,tr,payload=load_checkpoint(folder/f"model_{prefix}.pt")
            if tr.save_dict()!=data.transform(origin).save_dict():raise ValueError("Checkpoint transforms differ from cutoff-only fitting")
            checkpoint_pred,_=predict(model,data,origin,tr)
            np.testing.assert_allclose(checkpoint_pred,g.predicted_load_kw,atol=1e-7,rtol=0)
            accum={label:np.zeros(5) for label in ["all","no_record","半开","全开","开"]}
            with torch.no_grad():
                for batch in DataLoader(ds,batch_size=16,shuffle=False,num_workers=0):
                    history,hcov,fcov,events,target,mask,pw,dw=batch
                    train_pred=(model(history,hcov,fcov,events).numpy().astype(float)*tr.target_scale+tr.target_mean).clip(min=0)
                    train_true=target.numpy().astype(float)*tr.target_scale+tr.target_mean
                    error=train_pred-train_true
                    weights=pw.numpy().astype(float)*mask.numpy()
                    categories={"all":np.ones_like(weights,dtype=bool),"no_record":events.sum(dim=-1).numpy()==0,
                                "半开":events[:,:,0].numpy()>0,"全开":events[:,:,1].numpy()>0,"开":events[:,:,2].numpy()>0}
                    for label,condition in categories.items():
                        w=weights*condition
                        accum[label]+=np.array([w.sum(),(error**2*w).sum(),(np.abs(error)*w).sum(),(error*w).sum(),(train_pred*w).sum()])
            for label,totals in accum.items():
                if totals[0]>0:
                    training_states.append({"model_id":name,"window_id":window.window_id,"state":label,
                        "effective_weighted_points":totals[0],"RMSE_kw":float(np.sqrt(totals[1]/totals[0])),
                        "MAE_kw":float(totals[2]/totals[0]),"bias_kw":float(totals[3]/totals[0]),"mean_prediction_kw":float(totals[4]/totals[0]),
                        "note":"Overlap-weighted in-sample predictions; not external forecast performance"})
            if window.window_id==windows.window_id.iloc[0]:
                for group,module in model.named_children():
                    if group=="backbone":
                        for subgroup,part in module.named_children():
                            parameters.append({"model_id":name,"module":subgroup,"parameters":sum(p.numel() for p in part.parameters())})
                    else:
                        parameters.append({"model_id":name,"module":group,"parameters":sum(p.numel() for p in module.parameters())})
            if name=="tide_event_extrema":
                inputs=[torch.from_numpy(v).unsqueeze(0) for v in data.inputs(origin,tr)]
                with torch.no_grad():raw,base,adjustment=model.forward_parts(*inputs)
                adjust=adjustment.squeeze(0).numpy().astype(float)*tr.target_scale
                if np.any(adjust[~g.has_order.to_numpy(dtype=bool)]!=0):raise ValueError("Event branch leaked outside event gate")
                components.append(pd.DataFrame({"window_id":window.window_id,"timestamp":g.timestamp,"state":g.state,
                    "actual_load_kw":values,"predicted_load_kw":checkpoint_pred,
                    "backbone_component_kw":base.squeeze(0).numpy().astype(float)*tr.target_scale+tr.target_mean,
                    "event_adjustment_kw":adjust}))
            curves=[]
            for p in sorted(folder.glob(f"loss_inner_inner_{window.window_id}_*_{stamp}.csv")):
                c=pd.read_csv(p)
                curves.append(c.to_dict("records"))
                best=c.loc[c.validation_RMSE_kw.idxmin()]
                meta_path=p.with_name(p.name.replace("loss_","metadata_",1)).with_suffix(".json")
                meta=json.loads(meta_path.read_text(encoding="utf-8"))
                training.append({"model_id":name,"window_id":window.window_id,"inner_curve":p.name,
                    "logged_epochs":len(c),"best_epoch":int(best.epoch),"train_at_best_RMSE":best.train_point_RMSE_kw,
                    "best_validation_RMSE":best.validation_RMSE_kw,"first_validation_RMSE":c.validation_RMSE_kw.iloc[0],
                    "final_validation_RMSE":c.validation_RMSE_kw.iloc[-1],"final_training_RMSE":c.train_point_RMSE_kw.iloc[-1],
                    "final_vs_best_validation_increase_pct":(c.validation_RMSE_kw.iloc[-1]/best.validation_RMSE_kw-1)*100,
                    "minimum_training_RMSE":float(c.train_point_RMSE_kw.min()),
                    "final_vs_min_training_increase_pct":float((c.train_point_RMSE_kw.iloc[-1]/c.train_point_RMSE_kw.min()-1)*100),
                    "train_final_below_at_best":bool(c.train_point_RMSE_kw.iloc[-1]<best.train_point_RMSE_kw),
                    "checkpoint_best_epoch":meta["best_inner_epoch"]})
            if len(curves)!=2:raise ValueError("Expected two inner curves")
            selected,info=select_epoch(curves)
            selection=json.loads((folder/f"selection_{window.window_id}_{stamp}.json").read_text(encoding="utf-8"))
            if selected!=selection["selected_epoch"] or selected!=payload["epochs"]:raise ValueError("Epoch selection/retraining mismatch")
            curve_lookup[name,window.window_id]=curves
            outer_curve=pd.read_csv(folder/f"loss_{prefix}.csv")
            last=outer_curve.iloc[-1]
            spec=cfg["models"][name]
            auxiliary=spec["daily_max_weight"]*last.train_daily_max_MSE+spec["daily_min_weight"]*last.train_daily_min_MSE
            selection_rows.append({"model_id":name,"window_id":window.window_id,"selected_epochs":selected,
                "inner_mean_RMSE_at_selected":info["selected_mean_inner_RMSE_kw"],
                "outer_training_RMSE":last.train_point_RMSE_kw,"outer_RMSE":measures(g)["RMSE"],
                "training_point_MSE":last.train_point_MSE,"weighted_extrema_auxiliary":auxiliary,
                "auxiliary_fraction_total_loss":auxiliary/max(last.train_total_loss,1e-12)})
            del model
        del ds
    merged=pd.concat(all_rows,ignore_index=True)
    save_csv(merged,out/"evaluation_points.csv")
    groups=[]
    for dimension in ["state","horizon_day","hour","minute","load_group","window_id"]:
        for (name,key),g in merged.groupby(["model_id",dimension]):
            groups.append({"model_id":name,"dimension":dimension,"group":str(key),**measures(g)})
    grouped=pd.DataFrame(groups);save_csv(grouped,out/"stratified_metrics.csv")
    summaries=pd.DataFrame([{"model_id":name,**measures(g)} for name,g in merged.groupby("model_id")]).set_index("model_id")
    save_csv(summaries,out/"pooled_metrics.csv",index=True)
    daily=pd.DataFrame(daily);save_csv(daily,out/"daily_error_decomposition.csv")
    if not np.allclose(daily.SSE,daily.level_SSE+daily.shape_SSE,rtol=1e-12):raise ValueError("Daily SSE identity failed")
    train=pd.DataFrame(training);save_csv(train,out/"inner_generalization.csv")
    save_csv(pd.DataFrame(training_states),out/"in_sample_state_metrics.csv")
    selections=pd.DataFrame(selection_rows);save_csv(selections,out/"epoch_selection_and_loss_balance.csv")
    parameters=pd.DataFrame(parameters);save_csv(parameters,out/"parameter_counts.csv")
    write_json(out/"dataset_checks.json",dataset_checks)
    comps=pd.concat(components,ignore_index=True);save_csv(comps,out/"candidate_components.csv")
    state_stats=grouped.loc[grouped.dimension.eq("state")].copy()
    pivot=state_stats.pivot(index="group",columns="model_id",values="SSE").fillna(0)
    for name in cfg["models"]:pivot[f"{name}_excess_over_lightgbm"]=pivot[name]-pivot.lightgbm_reference
    pivot["candidate_minus_standard"]=pivot.tide_event_extrema-pivot.tide_small
    save_csv(pivot,out/"state_SSE_differences.csv",index=True)
    levels=daily.groupby("model_id").agg(SSE=("SSE","sum"),level_SSE=("level_SSE","sum"),shape_SSE=("shape_SSE","sum"),
            no_record_SSE=("no_record_SSE","sum"),no_record_level_SSE=("no_record_level_SSE","sum"),mean_daily_abs_bias=("bias_kw",lambda x:x.abs().mean()))
    levels["level_fraction_SSE"]=levels.level_SSE/levels.SSE
    levels["no_record_level_fraction_SSE"]=levels.no_record_level_SSE/levels.no_record_SSE
    save_csv(levels,out/"level_shape_summary.csv",index=True)
    min_groups=daily.assign(actual_min_group=np.where(daily.actual_min.eq(0),"zero_minimum_day","positive_minimum_day")).groupby(["model_id","actual_min_group"]).agg(days=("date","count"),min_MAE=("min_abs_error_kw","mean"),min_time_MAE=("min_time_error_min","mean"))
    save_csv(min_groups,out/"daily_minimum_by_actual_type.csv",index=True)
    fig,axes=plt.subplots(4,1,figsize=(14,12))
    colors={"tide_small":"#e68600","tide_event_extrema":"#1f77b4","lightgbm_reference":"#2b9348"}
    for ax,window in zip(axes,windows.window_id):
        sub=merged.loc[merged.window_id.eq(window)]
        actual=sub.loc[sub.model_id.eq("tide_small")]
        ax.plot(actual.timestamp,actual.actual_load_kw,color="black",linewidth=1.1,label="Observed")
        for name,g in sub.groupby("model_id"):
            ax.plot(g.timestamp,g.predicted_load_kw,linewidth=.75,alpha=.85,color=colors[name],label=name)
        ax.set(title=window,ylabel="Load (kW)");ax.legend(fontsize=7,ncol=4);ax.grid(alpha=.15)
    fig.tight_layout();fig.savefig(out/"all_four_forecast_curves.png",dpi=135);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(16,4.5))
    for name,g in grouped.loc[grouped.dimension.eq("horizon_day")].groupby("model_id"):
        g=g.assign(day=g.group.astype(int)).sort_values("day")
        axes[0].plot(g.day,g.RMSE,marker=".",color=colors[name],label=name)
        axes[1].plot(g.day,g.bias_kw,marker=".",color=colors[name],label=name)
    axes[0].set(xlabel="Forecast day",ylabel="Pooled RMSE (kW)",title="All four origins, each forecast day")
    axes[1].set(xlabel="Forecast day",ylabel="Signed mean error (kW)",title="Positive = overprediction");axes[1].axhline(0,color="gray",linewidth=.7)
    state_stats.pivot(index="group",columns="model_id",values="RMSE").plot.bar(ax=axes[2],rot=15,color=[colors[n] for n in state_stats.pivot(index="group",columns="model_id",values="RMSE").columns])
    axes[2].set(ylabel="RMSE (kW)",title="Order labels, categorical only")
    axes[0].legend(fontsize=7);axes[1].legend(fontsize=7);axes[2].legend(fontsize=7)
    fig.tight_layout();fig.savefig(out/"error_structure.png",dpi=135);plt.close(fig)
    fig,axes=plt.subplots(1,4,figsize=(18,4.3))
    for ax,window in zip(axes,windows.window_id):
        for name in cfg["models"]:
            curves=curve_lookup[name,window];length=min(map(len,curves))
            vals=np.array([[r["validation_RMSE_kw"] for r in c[:length]] for c in curves]).mean(axis=0)
            trains=np.array([[r["train_point_RMSE_kw"] for r in c[:length]] for c in curves]).mean(axis=0)
            epoch=selections.loc[selections.model_id.eq(name)&selections.window_id.eq(window),"selected_epochs"].iloc[0]
            ax.plot(np.arange(1,length+1),vals,color=colors[name],label=f"{name}: inner")
            ax.plot(np.arange(1,length+1),trains,color=colors[name],linestyle="--",label=f"{name}: train")
            ax.scatter([epoch],[vals[epoch-1]],color=colors[name],s=20)
        ax.set(title=window.removeprefix("development_"),xlabel="Epoch",ylabel="Mean inner RMSE (kW)");ax.legend(fontsize=6);ax.grid(alpha=.15)
    fig.tight_layout();fig.savefig(out/"inner_training_generalization.png",dpi=135);plt.close(fig)
    background=state_stats.loc[state_stats.group.eq("no_record")].set_index("model_id")
    excess_total=float(summaries.loc["tide_small","SSE"]-summaries.loc["lightgbm_reference","SSE"])
    excess_background=float(pivot.loc["no_record","tide_small_excess_over_lightgbm"])
    result={"source_run":stamp,"fit_artifacts_verified":fit_count,"outer_checkpoint_predictions_reproduced":8,
      "source_code_fingerprints_unchanged":True,"no_refitting":True,"no_module_ablation":True,
      "evaluation_rows":len(merged),"unique_target_points":len(merged)//3,
      "background_points":int(background.loc["tide_small","points"]),
      "standard_vs_lightgbm_excess_SSE_fraction_from_no_record":excess_background/excess_total,
      "inner_fits":len(train),"inner_epoch_min":int(train.logged_epochs.min()),"inner_epoch_max":int(train.logged_epochs.max()),
      "inner_final_validation_over_10pct_above_min":int(train.final_vs_best_validation_increase_pct.gt(10).sum()),
      "inner_train_continues_down_while_validation_over_10pct_above_min":int((train.train_final_below_at_best&train.final_vs_best_validation_increase_pct.gt(10)).sum()),
      "inner_final_training_over_10pct_above_own_min":int(train.final_vs_min_training_increase_pct.gt(10).sum()),
      "candidate_auxiliary_fraction_min":float(selections.loc[selections.model_id.eq("tide_event_extrema"),"auxiliary_fraction_total_loss"].min()),
      "candidate_auxiliary_fraction_max":float(selections.loc[selections.model_id.eq("tide_event_extrema"),"auxiliary_fraction_total_loss"].max()),
      "pooled_by_model":summaries.to_dict("index"),"no_record_by_model":background[["RMSE","MAE","bias_kw","points"]].to_dict("index"),
      "level_shape_by_model":levels.to_dict("index"),"parameter_counts":parameters.to_dict("records")}
    write_json(out/"findings.json",result)
    text=["# TiDE骨干落后原因检查", "",f"来源运行：`{stamp}`。本次只检查既有输出、loss和checkpoint；没有重训、改参数、移除模块或使用末段核验。", "",
      "## 1. 数据与工程链路", "",
      "24次拟合产物SHA256及原训练源码指纹通过；8个外层checkpoint重载预测与CSV一致。三个方法逐点时间、真实负荷和有效掩码一致；全部960点输出有限非负。重建四个训练集，确认训练目标严格早于截止、缺失不作标签、重叠点权重累加为1，checkpoint缩放与训练截止前重算一致。内层曲线重算选轮数与外层权重记录一致，未发现漏训练、错位、缩放/重载错误或未来目标进入输入的证据。此结论不是所有实现都无问题的形式化证明。", "",
      "## 2. 差距不只来自工单", "",
      f"每模型3840点评价，其中未记录工单{int(background.loc['tide_small','points'])}点。下表是合并点指标，不能与原报告的平均窗口RMSE直接混用。", "",
      "| 模型 | 全部点RMSE(kW) | 未记录工单点RMSE(kW) | 未记录工单点平均偏差(kW) |", "|---|---:|---:|---:|"]
    for name in summaries.index:text.append(f"| {name} | {summaries.loc[name,'RMSE']:.2f} | {background.loc[name,'RMSE']:.2f} | {background.loc[name,'bias_kw']:.2f} |")
    text += ["",f"标准TiDE相对LightGBM的额外平方误差中，{100*excess_background/excess_total:.1f}%来自未记录工单时点。不能只修工单点来弥补骨干整体差距；未记录工单也不等于确认正常工况。",
      "候选与标准的状态分层平方误差变化见state_SSE_differences.csv。正值表示候选变差，负值表示改善。这里只定位完整候选的预测变化，不将收益归因于某一个模块。", "",
      "## 3. 训练与泛化", "",
      f"16次内层训练实际{int(train.logged_epochs.min())}—{int(train.logged_epochs.max())} epoch；其中{result['inner_final_validation_over_10pct_above_min']}次在最后一个epoch的验证RMSE比自身最小值高10%以上，{result['inner_train_continues_down_while_validation_over_10pct_above_min']}次同时出现训练误差继续低于验证最佳轮次对应值。早停和外层选轮数已生效，不能把问题简单归为没有跑满300 epoch。外层早期停止也可能存在跨期欠拟合，不能由训练/验证差距单独认定因果。",
      f"同时，{result['inner_final_training_over_10pct_above_own_min']}/16条曲线末轮训练RMSE比自身最低值回升超过10%。存在优化波动，不能把所有验证退化都解释为训练误差持续下降造成的纯过拟合。当前固定学习率0.001且没有衰减；较低学习率/固定退火策略值得作为后续验证候选，但尚未测试其收益。训练集上的分状态加权误差见in_sample_state_metrics.csv，采用原始重叠权重，不能冒充外层成绩。",
      "网络约318万参数，训练起点约365个且高度重叠；这些起点不等于365个独立序列。参数大部分在展平编码与1344→960的全局线性映射中，详见parameter_counts.csv。容量、初始化与正则化值得作为下一轮候选，但减少容量是否有效尚未测试。", "",
      "## 4. 输入表达与目标取舍", "",
      "树模型显式获得合法同星期同槽、近期同槽均值、前一日同槽、近期均值/波动、28日水平比和预测距离；TiDE读取14天原始历史和协变量，需要自行学习这些映射。两类模型不是仅替换算法、其余完全相同的对照，因此不能据此断言TiDE架构一定更差。",
      "TiDE将20个输入通道投影到4维，再展平编码；这条压缩路径是否保留足够的稀有工单与分钟位置特征，需要后续实验，当前不能认定投影导致退化。",
      "预测距离诊断显示第8天附近的误差回升，两个网络后段均出现低估；这只是本轮四窗的描述，不能由此认定某一层是原因。逐距离偏差及完整四窗曲线均已保存，不能只选有利日期展示。",
      f"候选外层训练末轮的极值辅助项占总loss约{100*result['candidate_auxiliary_fraction_min']:.1f}%—{100*result['candidate_auxiliary_fraction_max']:.1f}%。权重0.1不意味着只占总loss的10%。每日最小值损失监督曲线最小值，不要求它位于真实最低点的时刻，所以数值改善不保证时间或其他时点改善。当前没有峰谷时间辅助项。",
      "完整日的误差可严格拆成日平均偏差项和去均值形状项，见level_shape_summary.csv；实际最低值为零/非零的日极值误差见daily_minimum_by_actual_type.csv。", "",
      "## 5. 下一步的优先级", "",
      "1. 先修正比较条件与骨干表达：在TiDE保留对照的前提下，尝试合法周周期参照加残差预测、明确近期水平输入；保持两种深度模型输入一致，并披露与旧树样本组织的差异。",
      "2. 将较小容量、周期性残差初始化/参照、学习率和更轻的极值权重作为预登记的小预算调优候选；选择只用内层，不能直接按本次外层逐窗选择配置。",
      "3. 若骨干仍明显落后，再按原计划比较TSMixerx等备选；不把继续叠加模块作为默认方案。",
      "4. 标准骨干与完整候选的主要比较稳定后再做消融。目前不宣称工单分支或极值损失的独立贡献。", "",
      "## 图表", "", "![误差结构](error_structure.png)", "", "![内层训练泛化](inner_training_generalization.png)", "", "![全部预测曲线](all_four_forecast_curves.png)", "",
      "可复现：`.\\.venv-baselines\\Scripts\\python.exe scripts/diagnose_backbone_pilot.py "+stamp+"`。只读取开发结果；不训练、不覆盖源实验。"]
    (out/"report.md").write_text("\n".join(text)+"\n",encoding="utf-8")
    verify()
    outputs={p.name:digest(p) for p in out.iterdir() if p.is_file()}
    write_json(out/"manifest.json",{"status":"completed","diagnosis_id":now,"source_manifest_sha256":digest(source/f"manifest_{stamp}.json"),
       "script_sha256":digest(Path(__file__)),"source_code_hashes":m["code_sha256"],"outputs_sha256":outputs,"no_refitting":True})
    print(str(out));print(json.dumps(result,ensure_ascii=False,indent=2))
    print("STATE SSE DIFFERENCES\n"+pivot.to_string());print("SELECTION AND LOSSES\n"+selections.to_string(index=False))


if __name__=="__main__":
    diagnose(sys.argv[1])
