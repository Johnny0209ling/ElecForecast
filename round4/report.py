"""Paired evaluation of the three common 730-day development windows."""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from baselines.deep.controlled_report import checked_prediction, valid_marker
from baselines.cpu_logging import write_json
from systematic.queue import OUTPUT as V3, read, sha
from src.data_audit import save_csv
from src.validation_protocol import validate_score_population


def report(folder, cfg, frame, origins, stage):
    stamp = folder.name
    anchor = cfg['reuse']
    smoke = cfg['smoke']
    windows = cfg['windows'][:1] if smoke else cfg['windows']
    names = [*cfg['benchmark'],anchor]
    if stage == 'ablation':
        names += list(cfg['ablation'])
    dest = folder/'reports'/stage
    dest.mkdir(parents=True,exist_ok=True)
    rows, strata, curves, proofs, daily_rows = [], [], [], [], []
    for name in names:
        for window in windows:
            reused = name == anchor and not smoke
            src = V3/cfg['reference'] if reused else folder
            path = src/name
            prefix = f'730d_{window}_{src.name}'
            if not valid_marker(path, prefix):
                raise ValueError('Invalid marker '+str(path))
            if reused and sha(path/f'success_{prefix}.json') != cfg['anchor_proofs'][window]['marker']:
                raise ValueError('Reference changed')
            saved = read(path/f'metrics_{prefix}.json')
            score, daily, pred, proof = checked_prediction(path/f'prediction_{prefix}.csv',
                                                          frame, origins[window], saved['score'])
            if score['valid_points'] != 960 or len(daily)!=10 or not np.all(pred.predicted_load_kw >= 0):
                raise ValueError('Incomplete forecast')
            proofs.append(dict(proof, model_id=name, window_id=window, reused=reused))
            meta = saved['fit']
            checkpoint = (path/f'model_{prefix}.pt').exists()
            if checkpoint != (name in cfg['ablation'] or reused) or (checkpoint and not meta['reload_verified']):
                raise ValueError('Checkpoint policy violation')
            count = meta.get('training_points',meta.get('samples',{}).get('unique_target_labels'))
            if count != cfg['anchor_proofs'][window]['training_points']:
                raise ValueError('Inconsistent eligible training targets')
            rows.append(dict(score,model_id=name,window_id=window,reused=reused,
                             unique_labels=count,seconds=saved['score']['seconds']))
            daily_rows.append(daily.assign(model_id=name,window_id=window))
            order = frame.loc[pred.index,'has_order_record'].astype(bool).to_numpy()
            err = (pred.predicted_load_kw-pred.actual_load_kw).to_numpy()
            for label, mask in [('order',order),('no_order',~order)]:
                pe = err[mask]
                strata.append(dict(model_id=name,window_id=window,stratum=label,n=len(pe),
                                   sse=pe@pe,absolute_sum=np.abs(pe).sum()))
            history = pd.read_csv(path/f'loss_{prefix}.csv')
            tree = name in cfg['tree_parameters']
            if history['iteration' if tree else 'epoch'].tolist()!=list(range(1,cfg['epochs']+1)):
                raise ValueError('Missing iteration')
            if not tree and not np.isclose(history.outer_RMSE_kw.iloc[-1],score['RMSE']):
                raise ValueError('Final epoch discrepancy')
            raw = history['development_rmse_kw' if tree else 'outer_raw_RMSE_kw']
            if not np.isfinite(raw).all():
                raise ValueError('Nonfinite history')
            curves.append(pd.DataFrame(dict(model_id=name,window_id=window,
                                            step=np.arange(1,len(raw)+1),raw_RMSE=raw)))
    detail = pd.DataFrame(rows)
    validate_score_population(detail,windows)
    metrics = ['RMSE','MAE','MAPE_pct','WAPE_pct','daily_max_MAE_kw','daily_min_MAE_kw',
               'peak_time_MAE_min','valley_time_MAE_min']
    summary = detail.groupby('model_id')[metrics].mean()
    summary['worst_RMSE'] = detail.groupby('model_id').RMSE.max()
    summary['sd_RMSE'] = detail.groupby('model_id').RMSE.std()
    summary = summary.sort_values(['RMSE','WAPE_pct'])
    grouped = pd.DataFrame(strata).groupby(['model_id','stratum'])[['n','sse','absolute_sum']].sum()
    grouped['pooled_RMSE'] = np.sqrt(grouped.sse/grouped.n)
    grouped['pooled_MAE'] = grouped.absolute_sum/grouped.n
    curve = pd.concat(curves).groupby(['model_id','step']).raw_RMSE.agg(['mean','std','count']).reset_index()
    matrix = detail.pivot(index='window_id',columns='model_id',values='RMSE')
    pairs = [(x,m) for x in cfg['tree_parameters'] for m in names if m not in cfg['tree_parameters']]
    if stage=='ablation':
        pairs += [(anchor,m) for m in cfg['ablation']] + [
            ('tide2_event','tide2_both'),('tide2_extrema','tide2_both')]
    paired = []
    for a,b in pairs:
        delta = summary.loc[b,metrics]-summary.loc[a,metrics]
        paired.append(dict(reference=a,candidate=b,windows=len(windows),wins=int((matrix[b]<matrix[a]).sum()),
                           RMSE_reduction_pct=-100*delta.RMSE/summary.loc[a,'RMSE'],
                           **{'delta_'+k:val for k,val in delta.items()}))
    tables = dict(summary=summary.reset_index(),window_metrics=detail,paired=pd.DataFrame(paired),
                  stratified=grouped.reset_index(),stratified_windows=pd.DataFrame(strata),
                  daily_extrema=pd.concat(daily_rows),curves=curve)
    for key,val in tables.items():
        save_csv(val,dest/f'{key}_{stamp}.csv')
    with PdfPages(dest/f'comparison_{stamp}.pdf') as pdf:
        def finish(fig, tag):
            fig.tight_layout()
            fig.savefig(dest/f'{tag}_{stamp}.png',dpi=150)
            pdf.savefig(fig)
            plt.close(fig)
        fig,ax = plt.subplots(figsize=(11,5))
        order = summary.iloc[::-1]
        bars=ax.barh(order.index,order.RMSE,color=['#156e76' if n.startswith('tide') else '#5377ad' for n in order.index])
        ax.bar_label(bars,fmt='%.1f',padding=4)
        ax.set(xlim=(0,order.RMSE.max()*1.16),xlabel='Mean window RMSE (kW)',
               title='Pipeline check only' if smoke else '730-day training history | April, July and October 2020')
        finish(fig,'ranking')
        fig,ax=plt.subplots(figsize=(13,6))
        for label,g in curve.groupby('model_id'):
            ax.plot(g.step,g['mean'],lw=1.6,label=label,ls='--' if label in cfg['tree_parameters'] else '-')
        ax.legend(loc='upper left',bbox_to_anchor=(1.01,1))
        ax.set(xlabel='Boosting round / epoch',ylabel='Mean raw RMSE (kW)',
               title='Pipeline check only' if smoke else 'Matched development windows | evaluation only')
        finish(fig,'all_curves')
    lines = ['# 第四轮 · '+('长历史模型对照' if stage=='benchmark' else '完整对照与工单、峰谷消融'),'',
             '**短程流程测试，仅验证代码。**' if smoke else '开发回测，730 天训练范围，seed 42，CPU 4 线程。使用第 300 轮，无早停。',
             '共同窗口为 '+'、'.join(windows)+'。主指标为逐窗 RMSE 的算术平均，点预测与极值误差单位为 kW，时间误差单位为分钟。',
             '树模型按十天构造样本，序列网络按天滑动并按标签重复覆盖次数加权。训练范围一致，样本形式及更新次数不同。',
             '同图曲线显示未截断的开发误差，正式分数采用非负截断。MAPE 仅统计非零点。工单分层使用合并点误差。',
             'tide2_plain 使用第三轮去投影归一化版本。event 只添加同刻工单分支，extrema 增加日峰谷损失，both 同时启用两者。',
             '所有 TiDE 版本均有基础工单信息。三窗单种子用于筛选，未使用末段核验集或九月空标签。','',
             '|模型|RMSE|MAE|MAPE %|WAPE %|峰值|谷值|峰时|谷时|最差窗口 RMSE|',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for label,r in summary.iterrows():
        lines.append('|'+label+'|'+'|'.join(f'{r[k]:.2f}' for k in metrics+['worst_RMSE'])+'|')
    lines.extend(['','|对照|候选|RMSE 降幅|胜窗数|','|---|---|---:|---:|'])
    for r in paired:
        lines.append('|{reference}|{candidate}|{RMSE_reduction_pct:+.2f}%|{wins}/{windows}|'.format(**r))
    lines.extend(['',f'![排名](ranking_{stamp}.png)','',f'![逐轮曲线](all_curves_{stamp}.png)'])
    (dest/f'report_{stamp}.md').write_text('\n'.join(lines),encoding='utf8')
    hashes={p.name:sha(p) for p in dest.iterdir() if p.name!='manifest.json'}
    write_json(dest/'manifest.json',dict(status='completed',stage=stage,smoke=smoke,windows=windows,
                                         models=names,verification=proofs,hashes=hashes))
