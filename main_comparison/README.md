# 第四轮节假日版与基线的三种子对照

> 历史图表中的“Ours”对应第四轮节假日版。当前正式模型使用额外的节假日残差修正，见[第五轮精度分析](../experiments/round5/accuracy.md)。

第四轮节假日版固定为小型 TiDE + 工单分支 + 节假日特征。该批次用于比较第四轮模型，不进行超参数搜索或最佳轮次选择。

## 协议

- 预测起点为 2020-04-01、2020-07-01、2020-10-01，每个窗口预测未来 10 天，共 960 个 15 分钟点。
- 各窗口仅使用预测起点之前的训练标签。特征预热需要的更早历史不作为额外训练标签。神经网络输入回看 14 天。
- 随机方法使用 seed 42、43、44。固定 CPU 4 线程。
- 第四轮节假日版、原 TiDE 各训练 300 epoch，CatBoost 训练 300 boosting round，使用最后一轮结果，不早停、不按评价成绩选轮次。
- Ridge 使用解析求解，SARIMAX 使用原统计建模流程，优化上限 300 次并检查是否收敛。两者没有神经网络意义上的 epoch。
- 只保存第四轮节假日版的最终权重。其他方法保留预测、指标、日志以及可用的迭代曲线，不保存权重。

## 方法与复用

| 方法 | 本轮工作 |
|---|---|
| 第四轮节假日版 | 复用 seed 42 的三个节假日实验结果，新增 seed 43、44，共 6 次训练 |
| 原 TiDE | 使用项目最初 `tide_control` 结构和原优化配置，无独立工单分支、无节假日新增特征，共 9 次训练 |
| 原 CatBoost | 复用第四轮 seed 42 的三个结果，新增 seed 43、44，共 6 次训练 |
| Ridge | 重新训练三个窗口，共 3 次求解 |
| SARIMAX Fourier | 重新训练三个窗口，共 3 次拟合 |
| 最近四周同星期同槽均值 | 复用已有三个窗口预测 |
| 前一天曲线重复 | 复用已有三个窗口预测 |

新增拟合共 27 次。确定性方法每个窗口只计算一次，在各 seed 的比较中引用同一结果，报告明确标注。这些方法的 seed 标准差为零不代表预测没有不确定性。

“原 TiDE”指本项目最初的 TiDE 风格实现，不是官方预训练模型。其宽度 64、编码与解码各 2 层，学习率 0.0003、权重衰减 0.0001。第四轮节假日版沿用前期已确定的小模型配置。不同方法保留各自预定超参数，共享数据、窗口与评价规则。第四轮节假日版包含新增节假日信息，当前主对比衡量完整方法效果，不能单独归因于模型结构；结构和特征的贡献需由消融实验检验。

## 启动与恢复

```powershell
.\.venv-baselines\Scripts\python.exe -m main_comparison.launch --smoke
.\.venv-baselines\Scripts\python.exe -m main_comparison.launch
# 只在原批次已停止时恢复，禁止重复启动
.\.venv-baselines\Scripts\python.exe -m main_comparison.launch --resume <run_id>
```

启动时验证来源结果的完整性、输入数据、软件版本及代码指纹。冻结配置和源码快照保存在批次目录。短程运行验证记录链路，不作为正式实验成绩。

## 产物位置

当前正式批次编号见 `outputs/main_comparison/active.json`，所有产物在 `outputs/main_comparison/<run_id>/`。

- `progress.json`：已完成拟合数、当前模型、seed、窗口、迭代及运行状态。
- `console_<run_id>.log`：任务开始、结束及异常记录。
- `settings.json`、`snapshot/`：冻结设置、复用来源及源码快照。
- `<model>/seed_<seed>/`：带时间戳的预测、逐日极值、指标、日志及曲线；第四轮节假日版另含 `model_*.pt` 最终权重。
- `report.md`、`comparison.pdf`：整批结束后生成的结果报告。
- `window_metrics.csv`：逐模型、逐 seed、逐窗口指标；`seed_metrics.csv`：每个 seed 的三窗口均值。
- `summary.csv`：先在 seed 内平均三个窗口，再计算三个 seed 的均值和样本标准差。
- `paired.csv`：第四轮节假日版相对各 baseline 的 RMSE 改善比例与配对胜出次数。
- `curves.csv`、`daily_extrema.csv`、`ranking.png`、`curves.png`、`training_loss.png`：绘图数据和图像。
- `report_manifest.json`：报告产物哈希及每份预测的校验、来源记录。

主指标为 RMSE，同时输出 MAE、MAPE、WAPE，以及每日最大/最小负荷误差、极值时刻误差。各方法在相同 960 点上评价。回测窗口每轮评价仅用于记录，不参与梯度、早停或轮次选择。该批次沿用既有天气与工单可用性假设，三个窗口属于已反复使用的开发回测窗口，结果不应宣称为全新独立测试集上的无偏泛化估计。
