# 第四轮节假日版与基线的三种子对照

> 历史图表中的“Ours”对应第四轮节假日版。当前正式模型使用额外的节假日残差修正，见[第五轮精度分析](../round5/accuracy.md)。

本目录对应已完成批次 `20261219T144925_0800_main_645a4106`。首先看 [report.md](report.md) 的均值表，再看 [comparison.pdf](comparison.pdf) 的误差条和训练曲线。完整实验经过、逐窗比较与结论见 [项目报告第 5.6 节](../../REPORT.md#56-第四轮三种子对照)。

| 文件 | 阅读用途 |
|---|---|
| [summary.csv](summary.csv) | 七种方法的均值、seed 标准差和最差窗口 |
| [seed_metrics.csv](seed_metrics.csv) | 每个 seed 的三窗口平均指标 |
| [window_metrics.csv](window_metrics.csv) | 63 条模型/seed/窗口记录，含逐点误差和日峰谷误差 |
| [paired.csv](paired.csv) | 第四轮节假日版相对各基线的改善比例、配对胜出次数 |
| [curves.csv](curves.csv) | 原 TiDE、第四轮节假日版、CatBoost 的逐轮训练与开发误差，神经网络另含 loss 和学习率 |
| [ranking.png](ranking.png)、[curves.png](curves.png)、[training_loss.png](training_loss.png) | 排名、误差曲线、神经网络训练 loss |
| [export_manifest.json](export_manifest.json) | 批次、协议摘要和导出文件 SHA-256 |

第四轮节假日版比原 TiDE 的平均 RMSE 降低 29.22%，比 CatBoost 高 0.74%。本轮是固定开发对照：所有方法采用三个共同窗口；规则方法按定义使用最近一天或四周，无参数训练。均值先在 seed 内平均窗口，再跨 seed 汇总。确定性方法的结果在三个 seed 引用相同来源，CatBoost 本次配置也得到一致结果。

代码位于 [main_comparison/](../../main_comparison/)。公开包提供聚合结果和训练实现，原始实测数据、逐点预测、逐日实际峰谷、模型权重和私有运行路径留在本地。运行器依赖本地上游产物与冻结指纹，完整重放条件见 [复现说明](../../REPRODUCE.md)。
