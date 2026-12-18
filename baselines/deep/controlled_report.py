"""Same-population reports, independent score checks and post-hoc error strata."""
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

from baselines.cpu_logging import write_json
from baselines.features import BaselineData
from src.data_audit import digest,save_csv
from src.validation_protocol import evaluate_forecast,point_metrics,validate_score_population


def valid_marker(folder,prefix):
    path=folder/f'success_{prefix}.json'
    if not path.exists():return False
    hashes=json.loads(path.read_text(encoding='utf-8'))['artifact_sha256']
    return bool(hashes) and all((folder/p).is_file() and digest(folder/p)==value for p,value in hashes.items())


def baseline_config(root,cfg):
    group=root/cfg['reference_run'];stamp=group.name
    config=json.loads((group/f'config_{stamp}.json').read_text(encoding='utf-8'))
    manifest=json.loads((group/f'manifest_{stamp}.json').read_text(encoding='utf-8'))
    if manifest['status']!='completed' or config['seed']!=cfg['seed'] or config['protocol_run']!=cfg['protocol_run']:
        raise ValueError('Completed seed/protocol matched baseline required')
    if digest(group/f'config_{stamp}.json')!=manifest['config_sha256']:raise ValueError('Baseline config changed')
    for name in ['lightgbm','xgboost','catboost']:
        settings=config['models'][name]
        if settings.get('n_estimators',settings.get('iterations'))!=300:raise ValueError('Baseline must have 300 rounds')
    return group,config


def validate_reference(root,cfg,windows):
    group,config=baseline_config(root,cfg)
    for name in config['models']:
        for window in windows.window_id:
            if not valid_marker(group.parent.parent/name/group.name,f'{window}_{group.name}'):
                raise ValueError(f'Baseline artifacts changed or incomplete: {name} {window}')


def checked_prediction(path,frame,origin,expected_score=None):
    """Independently recompute RMSE from the saved CSV, not training log values."""
    path=Path(path)
    with path.open(encoding='utf-8-sig',newline='') as source:rows=list(csv.DictReader(source))
    index=pd.date_range(origin,periods=960,freq='15min',name='timestamp')
    if len(rows)!=960 or not pd.DatetimeIndex([r['timestamp'] for r in rows]).equals(index):
        raise ValueError('Prediction grid differs from exact 960-point window')
    actual=np.array([float(r['actual_load_kw']) for r in rows]);prediction=np.array([float(r['predicted_load_kw']) for r in rows])
    np.testing.assert_allclose(actual,frame.load_kw.reindex(index).to_numpy(),rtol=1e-12,atol=1e-7,equal_nan=True)
    score,daily=evaluate_forecast(pd.Series(actual,index=index),pd.Series(prediction,index=index))
    finite=np.isfinite(actual)
    independent=math.sqrt(math.fsum((float(a)-float(p))**2 for a,p in zip(actual[finite],prediction[finite]))/int(finite.sum()))
    if not math.isclose(independent,score['RMSE'],rel_tol=1e-10):raise ValueError('Independent RMSE mismatch')
    if expected_score:
        for key in ['RMSE','MAE','WAPE_pct']:
            if not math.isclose(score[key],expected_score[key],rel_tol=1e-9,abs_tol=1e-7):raise ValueError(f'Incorrect saved {key}')
        if score['truth_signature']!=expected_score['truth_signature']:raise ValueError('Truth signature mismatch')
    proof={'path':str(path),'sha256':digest(path),'points':len(rows),'independent_RMSE':independent,'truth_signature':score['truth_signature']}
    return score,daily,pd.DataFrame({'actual_load_kw':actual,'predicted_load_kw':prediction},index=index),proof


def reference_records(root,cfg,stamp,group,frame,windows):
    folder=root/cfg['output_root']/'weekly_reference'/stamp;folder.mkdir(parents=True,exist_ok=True)
    data=BaselineData(frame,cfg['training']);records=[]
    for window in windows.itertuples():
        index=pd.date_range(window.origin,periods=960,freq='15min',name='timestamp')
        prediction=np.maximum(np.median(data.week_references(window.origin,weeks=4),axis=0),0)
        score,daily=evaluate_forecast(frame.load_kw.reindex(index),pd.Series(prediction,index=index))
        score.update(model_id='weekly_reference',window_id=window.window_id,origin=str(window.origin),seconds=0.)
        prefix=f'outer_{window.window_id}_{stamp}'
        save_csv(pd.DataFrame({'timestamp':index,'actual_load_kw':frame.load_kw.reindex(index).to_numpy(),'predicted_load_kw':prediction}),folder/f'prediction_{prefix}.csv')
        save_csv(daily,folder/f'extrema_{prefix}.csv');write_json(folder/f'metrics_{prefix}.json',{'score':score})
        records.append(score)
    save_csv(pd.DataFrame(records),group/f'weekly_reference_scores_{stamp}.csv')


def stratify_prediction(frame,prediction,origin,history_days):
    """Truth-derived strata are diagnostics only; jump threshold fits past labels."""
    origin=pd.Timestamp(origin);idx=prediction.index;actual=prediction.actual_load_kw.to_numpy();pred=prediction.predicted_load_kw.to_numpy()
    known=frame.reindex(idx);history=frame.load_kw.loc[(frame.index<origin)&(frame.index>=origin-pd.Timedelta(days=history_days))]
    threshold=max(float(history.diff().abs().quantile(.99)),.1)
    previous=frame.load_kw.reindex(idx-pd.Timedelta(minutes=15)).to_numpy()
    jump=np.abs(actual-previous);jump_label=np.where(~np.isfinite(jump),'unavailable',np.where(jump>threshold,'large_jump','other'))
    masks={
        'horizon_day':np.arange(960)//96+1,
        'order_record':np.where(known.has_order_record.fillna(False).to_numpy(dtype=bool),'recorded','unrecorded'),
        'order_state':known.state.fillna('no_record').astype(str).to_numpy(),
        'actual_level':np.where(~np.isfinite(actual),'missing',np.where(actual==0,'zero','positive')),
        'load_jump':jump_label,
        'time_of_day':np.array(['night','morning','afternoon','evening'])[idx.hour//6],
    }
    rows=[]
    for dimension,labels in masks.items():
        for value in np.unique(labels):
            selected=labels==value
            rows.append({'dimension':dimension,'stratum':str(value),'jump_threshold_kw':threshold if dimension=='load_jump' else None,
                         **point_metrics(actual[selected],pred[selected])})
    return rows


def paired_comparisons(scores,cfg,models):
    rows=[]
    for stage in cfg['stages']:
        for anchor,candidate in stage.get('comparisons',[]):
            if not {anchor,candidate}.issubset(models):continue
            a=scores.loc[scores.model_id.eq(anchor)].set_index('window_id')
            b=scores.loc[scores.model_id.eq(candidate)].set_index('window_id')
            if set(a.index)!=set(b.index):raise ValueError('Paired comparison populations differ')
            b=b.reindex(a.index)
            rows.append({'stage':stage['id'],'anchor':anchor,'candidate':candidate,'windows':len(a),
                         'anchor_mean_RMSE':a.RMSE.mean(),'candidate_mean_RMSE':b.RMSE.mean(),
                         'RMSE_reduction_pct':(1-b.RMSE.mean()/a.RMSE.mean())*100,
                         'windows_won':int((b.RMSE<a.RMSE).sum()),'windows_tied':int(np.isclose(b.RMSE,a.RMSE,rtol=0,atol=1e-9).sum())})
    return pd.DataFrame(rows)


def build_report(root,cfg,stamp,frame,windows,completed_models,stage):
    group=root/cfg['output_root']/'_comparisons'/stamp
    out=group/'reports'/stage;out.mkdir(parents=True,exist_ok=True)
    base_group,classic_cfg=baseline_config(root,cfg);bid=base_group.name
    records=[];proofs=[];strata=[];curves={};diagnostics=[]
    sources=[(name,base_group.parent.parent/name/bid,bid,False) for name in classic_cfg['models']]
    sources += [(name,root/cfg['output_root']/name/stamp,stamp,True) for name in [*completed_models,'weekly_reference']]
    for name,folder,run,is_deep in sources:
        per_curve=[]
        for window in windows.itertuples():
            prefix=f'{"outer_" if is_deep else ""}{window.window_id}_{run}'
            if name!='weekly_reference' and not valid_marker(folder,prefix):raise ValueError('Missing validated final artifacts')
            saved=json.loads((folder/f'metrics_{prefix}.json').read_text(encoding='utf-8'))
            score,_,prediction,proof=checked_prediction(folder/f'prediction_{prefix}.csv',frame,window.origin,saved['score'])
            score.update(model_id=name,window_id=window.window_id,origin=str(window.origin),seconds=saved['score'].get('seconds',0.))
            records.append(score);proof.update(model_id=name,window_id=window.window_id);proofs.append(proof)
            for row in stratify_prediction(frame,prediction,window.origin,cfg['training']['history_days']):
                row.update(model_id=name,window_id=window.window_id);strata.append(row)
            if name in completed_models:
                curve=pd.read_csv(folder/f'loss_{prefix}.csv')
                if list(curve.epoch)!=list(range(1,cfg['optimizer']['max_epochs']+1)):raise ValueError('Not all fixed epochs logged')
                per_curve.append(curve.outer_raw_RMSE_kw.to_numpy())
                last=curve.iloc[-1];meta=saved['fit']
                diagnostics.append({'model_id':name,'window_id':window.window_id,'parameters':meta['parameters'],'epochs':meta['epochs'],
                    'weights_saved':meta['weights_saved'],'train_RMSE_epoch_final':last.train_point_RMSE_kw,
                    'outer_RMSE_epoch_final':score['RMSE'],'generalization_gap_kw':score['RMSE']-last.train_point_RMSE_kw,
                    'point_loss_final':last.train_point_MSE,'max_loss_final':last.train_daily_max_MSE,
                    'min_loss_final':last.train_daily_min_MSE,'total_loss_final':last.train_total_loss,'seconds':meta['seconds']})
            elif name in ['lightgbm','xgboost','catboost']:
                curve=pd.read_csv(folder/f'loss_{prefix}.csv')
                if list(curve.iteration)!=list(range(1,301)):raise ValueError('Tree round coverage mismatch')
                # Smoke is a chain check only: do not imply 300 neural epochs.
                per_curve.append(curve.development_rmse_kw.to_numpy()[:cfg['optimizer']['max_epochs']])
        if per_curve:curves[name]=np.asarray(per_curve)
    scores=pd.DataFrame(records);validate_score_population(scores,windows.window_id)
    if len(scores)!=len(sources)*len(windows):raise ValueError('Incomplete model-window matrix')
    summary=scores.groupby('model_id').agg(mean_window_RMSE=('RMSE','mean'),std_window_RMSE=('RMSE','std'),
        mean_window_WAPE_pct=('WAPE_pct','mean'),mean_window_MAE=('MAE','mean'),worst_window_RMSE=('RMSE','max'),
        daily_max_MAE_kw=('daily_max_MAE_kw','mean'),daily_min_MAE_kw=('daily_min_MAE_kw','mean'),
        peak_time_MAE_min=('peak_time_MAE_min','mean'),valley_time_MAE_min=('valley_time_MAE_min','mean'),
        windows=('window_id','nunique'),fitting_seconds=('seconds','sum')).sort_values('mean_window_RMSE')
    strata=pd.DataFrame(strata)
    # Mean-window strata RMSE and pooled strata RMSE differ; export both explicitly.
    pooled=[]
    for (model,dimension,stratum),g in strata.groupby(['model_id','dimension','stratum']):
        n=g.valid_points.sum();weights=g.valid_points.to_numpy()
        rmse=math.sqrt(float(np.nansum(g.RMSE.to_numpy()**2*weights)/n)) if n else np.nan
        pooled.append({'model_id':model,'dimension':dimension,'stratum':stratum,'valid_points':int(n),
                       'windows_with_points':int((g.valid_points>0).sum()),'pooled_RMSE':rmse,'mean_window_stratum_RMSE':g.RMSE.mean()})
    paired=paired_comparisons(scores,cfg,set(completed_models));diagnostics=pd.DataFrame(diagnostics)
    save_csv(scores,out/f'window_metrics_{stamp}.csv');save_csv(summary,out/f'summary_{stamp}.csv',index=True)
    save_csv(strata,out/f'stratified_window_metrics_{stamp}.csv');save_csv(pd.DataFrame(pooled),out/f'stratified_summary_{stamp}.csv')
    save_csv(paired,out/f'paired_comparisons_{stamp}.csv');save_csv(diagnostics,out/f'training_diagnostics_{stamp}.csv')
    curve_rows=[]
    for name,values in curves.items():
        for i in range(values.shape[1]):curve_rows.append({'model_id':name,'step':i+1,'mean_window_RMSE':values[:,i].mean(),
            'std_across_windows':values[:,i].std(ddof=1) if len(values)>1 else 0.,'windows':len(values)})
    save_csv(pd.DataFrame(curve_rows),out/f'outer_curves_{stamp}.csv')
    with PdfPages(out/f'comparison_{stamp}.pdf') as pdf:
        def save(fig,name):
            fig.tight_layout();fig.savefig(out/f'{name}_{stamp}.png',dpi=140);pdf.savefig(fig);plt.close(fig)
        fig,ax=plt.subplots(figsize=(13,8));ordered=summary.sort_values('mean_window_RMSE',ascending=False)
        ax.barh(ordered.index,ordered.mean_window_RMSE,color=['#4477AA' if n in completed_models else '#AAB7C4' for n in ordered.index])
        ax.set(xlabel='Mean window RMSE (kW), lower is better',title=f'{stage}: same {len(windows)} development windows');ax.grid(axis='x',alpha=.2)
        save(fig,'final_rmse')
        fig,ax=plt.subplots(figsize=(15,7));palette=plt.get_cmap('tab20')
        for k,(name,values) in enumerate(curves.items()):
            mean=values.mean(axis=0);sd=values.std(axis=0,ddof=1) if len(values)>1 else np.zeros_like(mean);x=np.arange(1,len(mean)+1)
            ax.plot(x,mean,label=name,color=palette(k%20),lw=1.2);ax.fill_between(x,mean-sd,mean+sd,color=palette(k%20),alpha=.035)
        for k,name in enumerate(summary.index):
            if name not in curves:ax.axhline(summary.loc[name,'mean_window_RMSE'],ls='--',lw=.8,color=palette((k+9)%20),label=name+' (final reference)')
        ax.set(xlabel='Epoch / boosting round (different training units)',ylabel='Mean window RMSE (kW)',title='All methods, same window population; shading = across-window SD')
        ax.legend(loc='upper left',bbox_to_anchor=(1.01,1),fontsize=7);ax.grid(alpha=.2);save(fig,'all_methods_outer_curves')
        for definition in cfg['stages']:
            selected=list(dict.fromkeys(definition.get('reference_models',[])+definition['models']))
            selected=[n for n in selected if n in summary.index]
            if not definition['models'] or not all(n in summary.index for n in definition['models']):continue
            fig,axes=plt.subplots(1,2,figsize=(14,5))
            for k,name in enumerate(selected):
                if name in curves:
                    values=curves[name];axes[0].plot(np.arange(1,values.shape[1]+1),values.mean(axis=0),label=name,color=palette(k))
                else:axes[0].axhline(summary.loc[name,'mean_window_RMSE'],ls='--',label=name,color=palette(k))
            axes[0].set(xlabel='Epoch',ylabel='Mean window RMSE (kW)',title=definition['id']);axes[0].legend(fontsize=7);axes[0].grid(alpha=.2)
            if not diagnostics.empty:
                d=diagnostics[diagnostics.model_id.isin(selected)].groupby('model_id')[['train_RMSE_epoch_final','outer_RMSE_epoch_final']].mean()
                d.plot.bar(ax=axes[1],rot=30);axes[1].set(ylabel='RMSE (kW)',title='Final training / development error')
            save(fig,definition['id'])
        fig,ax=plt.subplots(figsize=(12,5));p=pd.DataFrame(pooled);p=p[p.dimension.eq('horizon_day')]
        for k,name in enumerate([*completed_models,'lightgbm','catboost','weekly_reference']):
            g=p[p.model_id.eq(name)].copy();g['day']=g.stratum.astype(int);g=g.sort_values('day');ax.plot(g.day,g.pooled_RMSE,marker='o',label=name,color=palette(k%20))
        ax.set(xlabel='Forecast horizon day',ylabel='Pooled RMSE (kW)',title='Error by forecast day (pooled across windows, not mean window RMSE)');ax.legend(fontsize=7,ncol=2);ax.grid(alpha=.2);save(fig,'horizon_diagnostics')
    lines=['# 四方向受控开发实验', '',f'运行：`{stamp}`；阶段：`{stage}`。',
        '**执行检查，不用于精度结论。**' if cfg['mode']=='smoke' else '固定seed42、CPU4线程、300 epoch，不早停，使用最终权重。',
        '',f'所有方法均使用相同{len(windows)}个开发窗口；各窗口960点。以下是开发结果，不是独立确认集结果。',
        '现有8项baseline的300轮结果校验指纹后复用；weekly_reference是无训练的四周同星期同槽中位数。原始工单低谷与零值保留。',
        '每个预测CSV均与审计真值对齐，并用独立标准库复算RMSE；每个模型必须覆盖全部固定窗口后才进入本表。',
        '', '| 方法 | 平均窗口RMSE(kW) | 平均WAPE(%) | 最差窗口RMSE | 日最大MAE | 日最小MAE | 峰时误差(分) | 谷时误差(分) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,r in summary.iterrows():lines.append(f'| {name} | {r.mean_window_RMSE:.2f} | {r.mean_window_WAPE_pct:.3f} | {r.worst_window_RMSE:.2f} | {r.daily_max_MAE_kw:.2f} | {r.daily_min_MAE_kw:.2f} | {r.peak_time_MAE_min:.1f} | {r.valley_time_MAE_min:.1f} |')
    lines += ['', '## 配对比较', '', '| 阶段 | 对照 | 候选 | RMSE下降(%) | 胜出窗口/总窗口 |', '|---|---|---|---:|---:|']
    for r in paired.itertuples():lines.append(f'| {r.stage} | {r.anchor} | {r.candidate} | {r.RMSE_reduction_pct:+.2f} | {r.windows_won}/{r.windows} |')
    lines += ['', '## 解读边界', '',
        '容量对照改变预先定义的容量组合，不归因到某一层；weight_decay和dropout分别只改变一个设置。后续两个阶段始终使用预先指定的tide_weight_decay作为锚点，不根据前一阶段分数临时换模型。',
        '周期input-only和reference-output同时改变输出参数化与对应零初始化；bounded与unbounded仅改变0.5训练标准差的tanh修正限幅。该限幅是待验证超参，不是业务固定状态效应。',
        '四格消融检验事件分支和峰谷损失；工单协变量在四格中均可见，所以不是“有无工单信息”的消融。',
        '组合loss的项和权重不同，不能用不同模型的total_loss大小排序；预测比较使用同口径RMSE/WAPE和峰谷指标。',
        '分层分析导出每窗口RMSE及跨窗口合并点RMSE、有效点数和覆盖；缺失真值不计误差，零值仍参与RMSE。突变阈值仅由各预测起点前历史差分的99分位数计算，真实负荷分层仅用于事后诊断。',
        '神经epoch与树round不是相同计算成本。逐轮图使用原始预测RMSE，静态参考及最终表使用非负截断；CPU时间另列。',
        '本轮属于探索与受控开发检验，单seed四窗口不能代替完整30窗口主要比较、多seed和独立末段确认。不得只根据有利指标宣称模型优越。',
        '',f'![所有方法逐轮曲线](all_methods_outer_curves_{stamp}.png)', '',f'![预测天数误差](horizon_diagnostics_{stamp}.png)']
    (out/f'report_{stamp}.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    files={p.name:digest(p) for p in out.iterdir() if p.is_file() and not p.name.startswith('manifest_')}
    write_json(out/f'manifest_{stamp}.json',{'status':'completed','stage':stage,'mode':cfg['mode'],'models':list(summary.index),
        'windows':windows.window_id.tolist(),'prediction_verification':proofs,'artifact_sha256':files})
    return out
