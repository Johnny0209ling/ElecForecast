# 实验结果

本目录收录已完成实验的聚合指标、配对比较和曲线。不同批次的历史长度、评价窗口与训练轮次有所不同，模型排名应以同一组共同窗口为准。

| 实验 | 评价范围 | 材料 |
|---|---|---|
| 最终方法3 seed 主对比 | 全部可用历史，三个共同窗口，seed 42、43、44，最终 300 轮 | [阅读说明](main_comparison/README.md) · [报告](main_comparison/report.md) · [汇总](main_comparison/summary.csv) · [逐窗](main_comparison/window_metrics.csv) · [逐 seed](main_comparison/seed_metrics.csv) · [曲线数据](main_comparison/curves.csv) · [PDF](main_comparison/comparison.pdf) |
| 传统基线 | 30 个开发窗，提升树 1000 轮 | [指标](baselines-30-windows/metrics.csv) · [图](baselines-30-windows/comparison.png) |
| 第一轮统一轮次对比 | 4 个开发窗，传统模型 300 轮。同期深度探索未完成 | [指标](baselines-300-rounds/metrics.csv) · [图](baselines-300-rounds/comparison.png) |
| 早期 TiDE | 4 个开发窗，使用内层验证选轮 | [指标](tide-pilot/metrics.csv) · [图](tide-pilot/comparison.png) |
| 第二轮 | 容量、周期、工单与峰谷对照，4 个开发窗 | [指标](round2/metrics.csv) · [配对](round2/paired.csv) · [逐轮曲线](round2/curves.png) |
| 第三轮骨干 | 365 天训练历史，4 个开发窗 | [指标](round3/backbones/metrics.csv) · [逐轮曲线](round3/backbones/curves.png) |
| 第三轮数据规模 | 180 天、365 天、全部可用历史，3 个共同窗口 | [指标](round3/history/metrics.csv) · [配对](round3/history/paired.csv) |
| 第三轮特征 | 四窗综合对照与归一化、投影维度和外生特征实验 | [指标](round3/features/metrics.csv) · [逐轮曲线](round3/features/curves.png) |
| 第四轮同历史对照 | 所有模型使用全部可用历史，3 个共同窗口 | [指标](round4/benchmark/metrics.csv) · [配对](round4/benchmark/paired.csv) · [逐轮曲线](round4/benchmark/curves.png) |
| 节假日特征对照 | TiDE 工单版与 LightGBM，使用全部可用历史，3 个共同窗口 | [报告](holiday_calendar/report.md) · [均值](holiday_calendar/summary.csv) · [逐窗](holiday_calendar/window_metrics.csv) · [配对](holiday_calendar/paired.csv) · [日历分组](holiday_calendar/by_calendar_group.csv) · [图](holiday_calendar/comparison.png) |
| 第五轮模型对比与 TiDE 消融 | 原版 CatBoost 和五组 TiDE，三个共同开发窗口 | [报告](round5/report.md) · [对比表](round5/comparison.png) · [曲线](round5/curves.png) · [均值](round5/summary.csv) · [逐窗](round5/window_metrics.csv) · [复现](../round5/README.md) |
| 正式预测交付 | Ours（B6），seed 42，第 300 轮，2021 年 9 月 1—10 日，共 960 点 | [说明与文件](final_prediction/README.md) · [提交文件](final_prediction/submission.csv) · [逐点预测](final_prediction/predictions.csv) · [日峰谷](final_prediction/daily_extrema.csv) · [冻结设置](final_prediction/settings.json) |

第四轮工单和峰谷消融已完成。查看[完整指标](round4/ablation/metrics.csv)、[配对对比](round4/ablation/paired.csv)、[逐轮曲线](round4/ablation/curves.png)和[代码](../round4/)。逐轮 CSV 是开发窗口误差的聚合记录，模型最终排名使用各窗口最终预测得分。
