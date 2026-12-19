"""Equal-window summaries, seed uncertainty, and traceable visualizations."""
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from baselines.deep.controlled_report import checked_prediction, valid_marker
from src.data_audit import save_csv
from src.validation_protocol import validate_score_population
from round4.run import sha, write, read

LABELS = {'ours':'Ours','tide_original':'Original TiDE','catboost':'CatBoost','ridge':'Ridge',
          'sarimax_fourier':'SARIMAX','multiweek_mean':'Four-week mean','seasonal_day':'Previous day'}


def build_report(folder, plan, sources, frame, origins, smoke):
    seeds = [42] if smoke else plan['seeds']
    windows = plan['windows'][:1] if smoke else plan['windows']
    records, proofs, curves, daily = [], [], [], []
    metrics = ['RMSE','MAE','MAPE_pct','WAPE_pct','daily_max_MAE_kw','daily_min_MAE_kw',
               'peak_time_MAE_min','valley_time_MAE_min']
    for model in plan['models']:
        for seed in seeds:
            source_seed = 42 if model in plan['deterministic'] else seed
            for window in windows:
                src,prefix = sources[model,source_seed,window]
                if not valid_marker(src,prefix):
                    raise ValueError('Result verification failed')
                saved=read(src/f'metrics_{prefix}.json')
                score, day, _, proof = checked_prediction(src/f'prediction_{prefix}.csv',frame,origins[window],saved['score'])
                records.append(dict(score,model_id=model,seed=seed,window_id=window,source_seed=source_seed,
                                    deterministic=model in plan['deterministic']))
                daily.append(day.assign(model_id=model,seed=seed,window_id=window))
                proofs.append(dict(proof,model_id=model,seed=seed,window_id=window,source_seed=source_seed))
                f=src/f'loss_{prefix}.csv'
                if f.exists() and model in ('ours','tide_original','catboost'):
                    data=pd.read_csv(f)
                    iterations='iteration' if model=='catboost' else 'epoch'
                    evaluation='development_rmse_kw' if model=='catboost' else 'outer_RMSE_kw'
                    training='train_rmse_kw' if model=='catboost' else 'train_point_RMSE_kw'
                    if model=='catboost':
                        kind='raw_model_output'
                    else:
                        kind='nonnegative_prediction'
                    curves.append(pd.DataFrame(dict(model_id=model,seed=seed,window_id=window,
                        step=data[iterations],training_RMSE=data[training],development_RMSE=data[evaluation],
                        curve_output=kind,train_loss=data['train_total_loss'] if model!='catboost' else np.nan,
                        learning_rate=data['learning_rate'] if model!='catboost' else np.nan)))
    rows=pd.DataFrame(records)
    for seed in seeds:
        validate_score_population(rows.loc[rows.seed.eq(seed)],windows)
    per_seed=rows.groupby(['model_id','seed'])[metrics].mean().reset_index()
    summary=per_seed.groupby('model_id')[metrics].agg(['mean','std'])
    summary.columns=['_'.join(c) for c in summary.columns]
    summary['worst_window_RMSE']=rows.groupby('model_id').RMSE.max()
    summary=summary.sort_values(['RMSE_mean','WAPE_pct_mean'])
    paired=[]
    for model in plan['models']:
        if model=='ours':
            continue
        ours=rows.loc[rows.model_id.eq('ours')].set_index(['seed','window_id'])
        other=rows.loc[rows.model_id.eq(model)].set_index(['seed','window_id']).reindex(ours.index)
        delta=ours.RMSE-other.RMSE
        paired.append(dict(baseline=model,RMSE_reduction_pct=100*(1-ours.RMSE.mean()/other.RMSE.mean()),
                           paired_wins=int((delta<0).sum()),paired_cases=len(delta),
                           mean_delta_RMSE=float(delta.mean())))
    all_curves=pd.concat(curves,ignore_index=True)
    save_csv(rows,folder/'window_metrics.csv')
    save_csv(per_seed,folder/'seed_metrics.csv')
    save_csv(summary.reset_index(),folder/'summary.csv')
    save_csv(pd.DataFrame(paired),folder/'paired.csv')
    save_csv(all_curves,folder/'curves.csv')
    save_csv(pd.concat(daily),folder/'daily_extrema.csv')
    lines=['# 三种随机种子的最终模型对照','',
           '短程运行，仅验证执行链路。' if smoke else
           '730 天训练历史，三个固定开发窗口，seed 42、43、44。每个 seed 内先平均三个窗口，再汇总 seed 的均值与样本标准差。',
           'Ours 为小型 TiDE + 工单分支 + 节假日。原 TiDE 沿用最初标准结构和原配置，其他 baseline 使用原特征。',
           'TiDE、Ours、CatBoost 使用第 300 轮结果。Ridge 直接求解，SARIMAX 最多 300 次迭代并要求收敛。',
           '确定性方法在各 seed 引用同一份结果。日历与工单可用性假设同已有实验。','',
           '| 方法 | RMSE 均值 | seed 标准差 | MAE 均值 | MAPE 均值 |',
           '|---|---:|---:|---:|---:|']
    for model,r in summary.iterrows():
        lines.append(f'| {LABELS[model]} | {r.RMSE_mean:.2f} | {r.RMSE_std:.2f} | {r.MAE_mean:.2f} | {r.MAPE_pct_mean:.2f}% |')
    lines+=['','[逐窗](window_metrics.csv) · [逐 seed](seed_metrics.csv) · [配对](paired.csv) · [逐轮](curves.csv)',
            '','曲线沿用各模型实际记录的预测口径，CatBoost 训练曲线为原始输出，其余模型回测曲线采用非负预测。',
            '','![模型对比](ranking.png)','','![逐轮误差](curves.png)','']
    (folder/'report.md').write_text('\n'.join(lines),encoding='utf8')
    with PdfPages(folder/'comparison.pdf') as pdf:
        def finish(fig,name):
            fig.tight_layout()
            fig.savefig(folder/f'{name}.png',dpi=150)
            pdf.savefig(fig)
            plt.close(fig)
        fig,ax=plt.subplots(figsize=(11,5))
        ordered=summary.iloc[::-1]
        ax.barh([LABELS[m] for m in ordered.index],ordered.RMSE_mean,
                 xerr=ordered.RMSE_std.fillna(0),capsize=4,color=['#17776d' if m=='ours' else '#6c809b' for m in ordered.index])
        ax.set(xlabel='Mean window RMSE (kW)',title='Smoke test only' if smoke else 'Three seeds | final models | error bars = seed SD')
        finish(fig,'ranking')
        fig,axes=plt.subplots(1,2,figsize=(13,5))
        for model,g in all_curves.groupby('model_id'):
            for ax,metric in zip(axes,['training_RMSE','development_RMSE']):
                by_seed=g.groupby(['seed','step'])[metric].mean().reset_index()
                curve=by_seed.groupby('step')[metric].agg(['mean','std'])
                ax.plot(curve.index,curve['mean'],label=LABELS[model])
                if len(seeds)>1:
                    ax.fill_between(curve.index,curve['mean']-curve['std'],curve['mean']+curve['std'],alpha=.12)
        for ax,title in zip(axes,['Training RMSE','Development RMSE']):
            ax.set(title=title,xlabel='Epoch / boosting round',ylabel='Mean RMSE (kW)')
            ax.legend(fontsize=8)
            ax.grid(alpha=.2)
        finish(fig,'curves')
        fig,ax=plt.subplots(figsize=(10,4.5))
        for model in ['ours','tide_original']:
            g=all_curves.loc[all_curves.model_id.eq(model)]
            curve=g.groupby('step').train_loss.mean()
            ax.plot(curve.index,curve,label=LABELS[model])
        ax.set(xlabel='Epoch',ylabel='Standardized weighted MSE',title='Training loss')
        ax.legend()
        finish(fig,'training_loss')
    files=[p for p in folder.iterdir() if p.suffix in ('.csv','.png','.pdf') or p.name=='report.md']
    write(folder/'report_manifest.json',dict(status='completed',smoke=smoke,windows=windows,seeds=seeds,
          models=plan['models'],verification=proofs,hashes={p.name:sha(p) for p in files}))
