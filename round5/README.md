# Round5 · 复现 TiDE 消融实验

[消融报告](../experiments/round5/report.md)比较六种方案。五种 TiDE 都使用 14 天输入，常规工单字段与独立工单分支分开处理。窗口和模型设置见 [plan.json](plan.json) 与 [plan_b.json](plan_b.json)，模型组装见 [run.py](run.py) 中的 `ablation_variants()`。

| 模型 | 独立工单分支 | 节假日特征 | 残差修正 |
|---|:---:|:---:|:---:|
| CatBoost | — | — | — |
| TiDE 基础版 | — | — | — |
| TiDE + 工单分支 | ✓ | — | — |
| TiDE + 节假日 | — | ✓ | — |
| TiDE + 工单分支 + 节假日 | ✓ | ✓ | — |
| EH-TiDE | ✓ | ✓ | ✓ |

[汇总表](../experiments/round5/summary.csv)的行序与上表一致，程序按 `model_id` 匹配结果。

## 复用 CatBoost

本文图表中的 CatBoost 沿用第四轮未加入节假日特征的配置。

两种导出方式都可通过 `--trees` 指定包含 `catboost/` 的[第四轮](../round4/fit.py)批次目录，支持原始批次和含 `predictions.csv` 的复现批次。导出时只读取CatBoost，复算三窗指标并与 TiDE 逐点核对真值。省略该参数可只导出 TiDE 消融结果。配对差值仅含 TiDE 对照。

## 从头训练五组 TiDE

按[数据准备步骤](../REPRODUCE.md)生成本机验证协议。在项目根目录运行以下命令，从头训练五组模型并导出六份 CSV 和六张图。请在 `outputs/round5/` 下指定尚未创建的目录。缺少中文字体时，导出命令可附加 `--csv-only`。

```powershell
$protocol = Read-Host "本机验证协议目录"
python -m round5.run --protocol-run $protocol --ablation --parallel
$batch = Read-Host "上一步输出的完整批次目录"
$trees = Read-Host "第四轮CatBoost 所在批次目录"
$dest = Read-Host "新建的汇总目录"
python -m round5.ablation --batch $batch --trees $trees --destination $dest
```

## 单独补跑 TiDE + 节假日

已有其余四种 TiDE 的同批次或同协议结果时，可单独训练此方案再合并评分。

```powershell
$protocol = Read-Host "本机验证协议目录"
python -m round5.run --protocol-run $protocol --holiday-only --parallel
$base = Read-Host "含 tide2_plain 和 tide2_event 的复现批次"
$holiday = Read-Host "上一步输出的节假日版批次"
$a = Read-Host "包含 TiDE + 工单分支 + 节假日的批次"
$b = Read-Host "包含 EH-TiDE 的批次"
$trees = Read-Host "第四轮CatBoost 所在批次目录"
$dest = Read-Host "新建的汇总目录"
python -m round5.ablation --baseline $base --holiday $holiday --combined $a --final $b --trees $trees --destination $dest
```

[导出程序](ablation.py)核验六个模型共 18 份逐窗预测和 300 轮训练曲线。含CatBoost 的批次生成的 `local/forecast.png` 已收录为[实际负荷与模型预测曲线](../experiments/round5/forecast.png)。重新生成该图需要逐点数据，运行上述导出命令时需指定 `--trees`。逐点实测与预测 CSV、原始附件、权重及日志留在本地。中断后可在原并行训练命令末尾添加 `--resume <批次目录>`。

运行 `python -m round5.ablation_plots` 可直接用共享 CSV 重绘模型对比表、300 轮曲线、逐日误差变化图、日最大与最小负荷对比图和峰谷时刻误差图，无需重新训练。

## EH-TiDE 的多种子验证

EH-TiDE 的正式预测使用随机种子 42 和第 300 轮权重。种子 43、44 仅用于[稳定性分析](../experiments/round5/accuracy.md)。

固定最终模型、数据、窗口和训练设置，只改变随机种子。复用已有的 42 批次时，跳过第一条训练命令。每次训练会打印批次目录。

```powershell
$protocol = Read-Host "本机验证协议目录"
python -m round5.run --protocol-run $protocol --final-seed 42 --parallel
python -m round5.run --protocol-run $protocol --final-seed 43 --parallel
python -m round5.run --protocol-run $protocol --final-seed 44 --parallel
$s42 = Read-Host "含最终模型的 42 批次目录"
$s43 = Read-Host "43 批次目录"
$s44 = Read-Host "44 批次目录"
python -m round5.multiseed $s42 $s43 $s44 --destination outputs/round5/seed_check
```

九份预测全部通过校验后，程序将结果写入 `experiments/round5/seeds/`。如需另存，可指定 `--report`。原始预测与权重留在本地批次目录。

程序按种子、窗口和实测值签名核对[主对比逐窗记录](../experiments/main_comparison/window_metrics.csv)。`ours` 沿用主对比中的第四轮标识，`round5` 表示第五轮最终模型。两轮的模型配置和实验任务不同。

| 文件 | 内容 |
|---|---|
| `summary.csv` | 八种方法的均值、种子间样本标准差及最差窗口 RMSE |
| `seed_metrics.csv` | 各方法在每个种子下的三窗等权平均，共 24 行 |
| `window_metrics.csv` | 各方法的逐种子、逐窗误差和峰谷指标，共 72 行 |
| `paired.csv` | 第五轮相对七种方法的 RMSE 降幅、配对胜出次数及平均差值 |

## 正式预测

```powershell
$protocol = Read-Host "本机验证协议目录"
python -m round5.run --protocol-run $protocol --forecast
```

正式预测独立运行，无需先跑回测。使用 EH-TiDE 和 seed 42，标签截止于 2021 年 8 月 31 日 23:45。训练至第 300 轮后一次预测 9 月 1—10 日。未来天气和计划工单来自测试附件。每 25 轮保存一次断点，中断后可在命令后加 `--resume <批次目录>`。

本地批次目录 `outputs/round5/*_forecast_seed42_*/` 下的 `submission.csv` 保留原附件表头、时间文本与编码，`predictions.csv` 提供标准时间列和 960 个预测值，`daily_extrema.csv` 列出十天的日最大、最小负荷及出现时刻，并列时取最早时刻。原附件保持不变。正式期没有实测标签，不计算误差指标。

2026 年 12 月 20 日已生成正式批次 `20261220T094838Z_forecast_seed42_65e3507f`，归档于[正式预测交付目录](../experiments/final_prediction/README.md)：提交文件、逐点预测、日峰谷表和冻结设置均已公开保存。
