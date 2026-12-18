"""Verified, paired development reports. Never pool different window sets."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from baselines.deep.controlled_report import checked_prediction, valid_marker, baseline_config
from baselines.cpu_logging import write_json
from src.validation_protocol import validate_score_population
from src.data_audit import digest, save_csv


def report(root, group, settings, frame, origins, stage, jobs):
    out = group/'reports'/stage
    out.mkdir(parents=True, exist_ok=True)
    stamp, old = group.name, settings['predecessor']
    smoke = settings['smoke']
    scale = stage == 'scale'
    windows = settings['scale_windows' if scale else 'windows']
    if smoke:
        windows = settings['scale_windows'][:1]
    days = settings['history_days'] if scale else [365]
    names = list(settings['scale_models'] if scale else settings['backbones'])
    if stage == 'representation':
        names += settings['representation']
    cpu_group, cpu = baseline_config(root, settings)
    sources = []
    for day in days:
        for name in names:
            for win in windows:
                if not any(j[1:] == (name,day,win) for j in jobs):
                    raise ValueError('Unplanned model/window')
                sources.append((name,day,win,group/name,f'{day}d_{win}_{stamp}','new'))
    if not scale and not smoke:
        for win in windows:
            for name in cpu['models']:
                sources.append((name,365,win,cpu_group.parent.parent/name/cpu_group.name,
                                f'{win}_{cpu_group.name}','classic'))
            for name in settings['reuse_v2']:
                sources.append((name,365,win,root/'outputs/controlled_experiments'/name/old,
                                f'outer_{win}_{old}','v2'))
    rows, proofs, curves, details = [], [], {}, []
    for name, day, win, folder, prefix, kind in sources:
        if not valid_marker(folder, prefix):
            raise ValueError(f'Invalid artifacts for {name} {win}')
        saved = json.loads((folder/f'metrics_{prefix}.json').read_text(encoding='utf-8'))
        score, _, _, proof = checked_prediction(folder/f'prediction_{prefix}.csv', frame, origins[win], saved['score'])
        label = f'{name}_{day}d' if scale else name
        score.update(model_id=label, window_id=win, seconds=saved['score']['seconds'])
        rows.append(score)
        proofs.append(dict(proof, model_id=label, window=win))
        if kind == 'classic' and name not in ('lightgbm','xgboost','catboost'):
            continue
        history = pd.read_csv(folder/f'loss_{prefix}.csv')
        tree = kind == 'classic'
        steps = history['iteration' if tree else 'epoch']
        if steps.tolist() != list(range(1,settings['epochs']+1)):
            raise ValueError('Missing iterations')
        curves.setdefault(label, []).append(history['development_rmse_kw' if tree else 'outer_raw_RMSE_kw'].to_numpy())
        if kind == 'new':
            meta = saved['fit']
            expected = bool(settings['models'][name].get('candidate'))
            if expected != (folder/f'model_{prefix}.pt').exists() or expected != bool(meta.get('reload_verified')):
                raise ValueError('Invalid weight storage or reload')
            if not np.isclose(history.outer_RMSE_kw.iloc[-1],score['RMSE']):
                raise ValueError('Final score differs from final epoch')
            details.append(dict(model_id=label, window_id=win, history_days=day, parameters=meta['parameters'],
                                samples=meta['samples']['samples'], labels=meta['samples']['unique_target_labels'],
                                optimizer_steps=meta['steps'], train_RMSE=history.train_point_RMSE_kw.iloc[-1],
                                outer_RMSE=score['RMSE'], seconds=meta['seconds'], **meta['sensitivity']))
    scores = pd.DataFrame(rows)
    validate_score_population(scores, windows)
    diagnostics = pd.DataFrame(details)
    summary = scores.groupby('model_id').agg(
        RMSE=('RMSE','mean'), WAPE_pct=('WAPE_pct','mean'), MAE=('MAE','mean'), worst_RMSE=('RMSE','max'),
        max_MAE=('daily_max_MAE_kw','mean'), min_MAE=('daily_min_MAE_kw','mean'),
        peak_minutes=('peak_time_MAE_min','mean'), valley_minutes=('valley_time_MAE_min','mean'),
        fit_seconds=('seconds','sum')).sort_values(['RMSE','WAPE_pct'])
    if scale:
        pairs = [(f'{name}_365d',f'{name}_{day}d') for name in names for day in (180,730)]
    elif stage == 'backbones':
        pairs = [('catboost', name) for name in names] + [('nlinear','dlinear'),('nlinear','tcn'),('tide_weight_decay','tide2_plain')]
    else:
        pairs = settings['feature_pairs']
    paired = []
    pivot = scores.pivot(index='window_id', columns='model_id', values='RMSE')
    for a, b in pairs:
        if smoke and (a not in pivot or b not in pivot):
            continue
        paired.append(dict(control=a, candidate=b, reduction_pct=100*(1-pivot[b].mean()/pivot[a].mean()),
                           wins=int((pivot[b]<pivot[a]).sum()), windows=len(windows)))
    trend = []
    for label, runs in curves.items():
        if len(runs) != len(windows):
            raise ValueError('Incomplete training curves')
        for i, values in enumerate(np.asarray(runs).T):
            trend.append(dict(model_id=label, step=i+1, mean_RMSE=values.mean(),
                              sd=values.std(ddof=1) if len(values)>1 else 0., windows=len(values)))
    agg = pd.DataFrame(trend)
    for key, table in [('summary',summary.reset_index()), ('window_metrics',scores), ('paired',pd.DataFrame(paired)),
                       ('training_and_sensitivity',diagnostics), ('curves',agg)]:
        save_csv(table, out/f'{key}_{stamp}.csv')
    with PdfPages(out/f'comparison_{stamp}.pdf') as pdf:
        def finish(fig, tag):
            fig.tight_layout()
            fig.savefig(out/f'{tag}_{stamp}.png', dpi=145)
            pdf.savefig(fig)
            plt.close(fig)
        fig, ax = plt.subplots(figsize=(12, max(4, len(summary)*.36)))
        ordered = summary.iloc[::-1]
        bars = ax.barh(ordered.index, ordered.RMSE, color=['#16716c' if n in diagnostics.model_id.values else '#93a4bb' for n in ordered.index])
        ax.bar_label(bars, fmt='%.0f', padding=4)
        ax.set_xlim(0,summary.RMSE.max()*1.16)
        ax.set(xlabel='Mean window RMSE (kW)', title=f'{stage}  |  {len(windows)} matched windows')
        finish(fig,'ranking')
        fig, ax = plt.subplots(figsize=(14,7))
        for i, (label, g) in enumerate(agg.groupby('model_id')):
            color = plt.get_cmap('tab20')(i%20)
            ax.plot(g.step,g.mean_RMSE,label=label,color=color,lw=1.4,ls='-' if i<20 else '-.')
            ax.fill_between(g.step,g.mean_RMSE-g.sd,g.mean_RMSE+g.sd,alpha=.035,color=color)
        for i, label in enumerate(summary.index.difference(agg.model_id)):
            ax.axhline(summary.loc[label,'RMSE'], ls='--', lw=.9, color=plt.get_cmap('Dark2')(i),label=label+' (final)')
        ax.set(xlabel='Epoch / boosting round',ylabel='Mean raw RMSE (kW)',title='Matched windows  |  shading = across-window SD')
        ax.legend(loc='upper left',bbox_to_anchor=(1.01,1),fontsize=8)
        finish(fig,'all_curves')
    lines = ['# '+dict(backbones='骨干选型',scale='训练数据规模',representation='特征表达与总体对照')[stage],
             '', '流程检查，禁止用于精度结论。' if smoke else '固定 seed 42、CPU 4 线程、300 轮，使用最终轮。结果属于开发回测。',
             '', '共同窗口为 '+ '、'.join(windows)+'。按窗口等权平均，RMSE 越低越好。',
             '训练曲线采用未经截断的预测，最终指标采用非负截断。静态方法以最终值作参照。',
             'MLP 使用树模型逐点样本，批大小 1024。时序模型按每日预测起点训练，批大小 16。两类方法的更新次数与可见信息不同。',
             'NLinear、DLinear、TCN 的基础版仅看负荷，后缀 x 版另用统一的逐时刻外生变量线性映射。',
             '训练天数改变时，优化步数也会变化。投影宽度改变时，编码层参数量也会变化。单种子结果不用于显著性声明。',
             '敏感性列给出分别将未来天气、日历或工单相关列替换为训练均值时，预测的平均绝对变化，只用于诊断。',
             '', '|模型|RMSE (kW)|WAPE (%)|最差窗 RMSE|日峰 MAE|日谷 MAE|峰时误差 (分)|谷时误差 (分)|',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for n,r in summary.iterrows():
        lines.append(f'|{n}|{r.RMSE:.1f}|{r.WAPE_pct:.2f}|{r.worst_RMSE:.1f}|{r.max_MAE:.1f}|{r.min_MAE:.1f}|{r.peak_minutes:.1f}|{r.valley_minutes:.1f}|')
    lines.extend(['','|对照|方案|RMSE 降幅|胜出窗口|','|---|---|---:|---:|'])
    for r in paired:
        lines.append('|{control}|{candidate}|{reduction_pct:+.2f}%|{wins}/{windows}|'.format(**r))
    lines.extend(['',f'![排名](ranking_{stamp}.png)','',f'![曲线](all_curves_{stamp}.png)'])
    (out/f'report_{stamp}.md').write_text('\n'.join(lines),encoding='utf-8')
    write_json(out/'manifest.json',dict(status='completed', stage=stage, windows=windows, models=summary.index.tolist(),
               verification=proofs, hashes={p.name:digest(p) for p in out.iterdir() if p.name!='manifest.json'}))
