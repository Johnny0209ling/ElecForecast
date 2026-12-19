# Round5 · 复现 TiDE 消融实验

[本轮报告](../experiments/round5/report.md)对比原版 CatBoost 和五个 TiDE 版本。窗口、随机种子、训练轮次见 [plan.json](plan.json)，残差分支配置见 [plan_b.json](plan_b.json) 的 B6。五组 TiDE 由 [run.py](run.py) 的 `ablation_variants()` 组装，均使用 14 天输入。

| 实验标识 | 展示名称 | 独立工单分支 | 节假日特征 | 节假日残差修正 | 训练历史 |
|---|---|---|---|---|---|
| catboost | 原版 CatBoost | — | 关 | — | 730 天 |
| tide2_plain | 基础版 | 关 | 关 | 关 | 730 天 |
| tide2_event | 工单分支版 | 开 | 关 | 关 | 730 天 |
| tide2_holiday | 节假日版 | 关 | 开 | 关 | 730 天 |
| A2 | 组合版 | 开 | 开 | 关 | 全部可用 |
| B6 | Ours | 开 | 开 | 开 | 全部可用 |

## 复用原版 CatBoost

两种导出方式都可通过 `--trees` 指定包含 `catboost/` 的[第四轮](../round4/fit.py)批次目录，支持原始批次和含 `predictions.csv` 的复现批次。导出时只读取原版 CatBoost，复算三窗指标并与 TiDE 逐点核对真值。省略该参数可只导出 TiDE 消融结果。配对差值仅含 TiDE 对照。

## 从头训练五组 TiDE

按[数据准备步骤](../REPRODUCE.md)生成本机验证协议。在项目根目录运行以下命令，从头训练五组模型并导出五张汇总 CSV 和三张对比图。请在 `outputs/round5/` 下指定尚未创建的目录。缺少中文字体时，导出命令可附加 `--csv-only`。

```powershell
$protocol = Read-Host "本机验证协议目录"
python -m round5.run --protocol-run $protocol --ablation --parallel
$batch = Read-Host "上一步输出的完整批次目录"
$trees = Read-Host "第四轮原版 CatBoost 所在批次目录"
$dest = Read-Host "新建的汇总目录"
python -m round5.ablation --batch $batch --trees $trees --destination $dest
```

## 只补跑节假日版

已有相同数据和协议下的基础版、工单分支版、A2 和 B6 时，执行以下命令即可。

```powershell
$protocol = Read-Host "本机验证协议目录"
python -m round5.run --protocol-run $protocol --holiday-only --parallel
$base = Read-Host "含 tide2_plain 和 tide2_event 的 730 天复现批次"
$holiday = Read-Host "上一步输出的节假日版批次"
$a = Read-Host "包含 A2 的批次"
$b = Read-Host "包含 B6 的批次"
$trees = Read-Host "第四轮原版 CatBoost 所在批次目录"
$dest = Read-Host "新建的汇总目录"
python -m round5.ablation --baseline $base --holiday $holiday --combined $a --final $b --trees $trees --destination $dest
```

[导出程序](ablation.py)核验六个模型共 18 份逐窗预测和 300 轮训练曲线。导出目录中的 `local/` 保存逐点预测和实测负荷对照图，与原始数据、权重及日志一同留在本地。中断后可在原并行训练命令末尾添加 `--resume <批次目录>`。
