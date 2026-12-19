"""Compare with and without calendar inputs over the same forecast timestamps."""


def build_report(folder, plan, paired):
    import numpy as np
    import pandas as pd
    from matplotlib import pyplot as plt
    from round4.run import sha, write
    from src.data_audit import save_csv
    from src.validation_protocol import validate_score_population

    results = []
    groups = []
    for (model,window,variant),(score,points,days) in paired.items():
        results.append(dict(score,model_id=model+'_'+variant,model=model,window_id=window,variant=variant))
        errors = (points['predicted_load_kw']-points['actual_load_kw']).to_numpy()
        holiday = days.is_holiday.astype(bool).to_numpy()
        makeup = days.is_makeup_workday.astype(bool).to_numpy()
        for group,mask in {'holiday':holiday,'makeup_workday':makeup,'regular':~(holiday|makeup),
                           'first_2_days':np.arange(len(days))<192}.items():
            errors_in_group=errors[mask]
            groups.append(dict(model=model,window_id=window,variant=variant,group=group,n=int(mask.sum()),
                               RMSE=float(np.sqrt(np.mean(errors_in_group**2))) if mask.any() else np.nan,
                               MAE=float(np.mean(np.abs(errors_in_group))) if mask.any() else np.nan,
                               bias=float(np.mean(errors_in_group)) if mask.any() else np.nan))
    metrics=pd.DataFrame(results)
    validate_score_population(metrics,plan['windows'])
    summary=metrics.groupby(['model','variant'])[['RMSE','MAE','MAPE_pct','WAPE_pct','daily_max_MAE_kw',
            'daily_min_MAE_kw','peak_time_MAE_min','valley_time_MAE_min']].mean().reset_index()
    wide=metrics.pivot(index=['model','window_id'],columns='variant',values='RMSE').reset_index()
    wide['RMSE_change_pct']=100*(wide.holiday/wide.original-1)
    for n,table in [('window_metrics',metrics),('summary',summary),('paired',wide),('by_calendar_group',pd.DataFrame(groups))]:
        save_csv(table,folder/f'{n}.csv')
    caption='短程流程测试，试跑轮数为 2，结果仅用于验证执行。' if plan['smoke'] else '正式对照。训练轮数为 300，无早停。采用最后一轮预测。'
    lines=['# 节假日特征对照','',caption,'','使用中国大陆全国性放假和调休安排作为项目假设。'
           '输入包含是否放假、是否补班、假期日序，按通知公布日期筛选。','',
           '| 模型 | 窗口 | 原配置 RMSE | 加日历 RMSE | RMSE 变化 |','|---|---|---:|---:|---:|']
    if not plan['smoke']:
        for r in wide.itertuples(index=False):
            lines.append(f'| {r.model} | {r.window_id} | {r.original:,.2f} | {r.holiday:,.2f} | {r.RMSE_change_pct:+.2f}% |')
    lines+=['','[分窗指标](window_metrics.csv) · [均值](summary.csv) · [按日历分组误差](by_calendar_group.csv)','','![分窗对照](comparison.png)','']
    (folder/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    fig, axes=plt.subplots(1,len(plan['models']),figsize=(11,4.5),constrained_layout=True,sharey=True)
    for ax,model in zip(axes,plan['models']):
        g=wide.loc[wide.model.eq(model)].sort_values('window_id')
        x=np.arange(len(g))
        ax.bar(x-.18,g.original,.36,label='Round-four control',color='#71829a')
        ax.bar(x+.18,g.holiday,.36,label='With calendar',color='#17776d')
        ax.set(title=model,xticks=x,xticklabels=[v.split('_')[-1] for v in g.window_id],ylabel='RMSE (kW)')
        ax.legend(fontsize=8)
        ax.grid(axis='y',alpha=.2)
        ax.set_axisbelow(True)
    if plan['smoke']:
        fig.suptitle('Smoke test only — different epoch budgets')
    fig.savefig(folder/'comparison.png',dpi=150)
    plt.close(fig)
    write(folder/'report_manifest.json',dict(status='completed',smoke=plan['smoke'],
          forecasts=len(paired),windows=plan['windows'],hashes={p:sha(folder/p) for p in
          ('report.md','comparison.png','summary.csv','window_metrics.csv','paired.csv','by_calendar_group.csv')}))
