# ElecForecast

区域电力负荷预测项目。每次预测覆盖未来 10 天，共 960 个 15 分钟负荷值，并输出每天的最大、最小负荷及出现时刻。

[项目报告](REPORT.md) · [实验结果索引](experiments/README.md) · [运行与复现](REPRODUCE.md) · [输入格式](data/README.md)

## 快速运行

使用 Python 3.12。在 Windows PowerShell 中从仓库根目录执行。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m scripts.demo
```

命令会生成合成数据并执行审计、历史回测和未来预测。结果写入 `outputs/demo/<id>/forecasts/`，含两个基线的逐点预测、峰谷表及回测指标。也可以用 Conda 创建环境，参见[复现说明](REPRODUCE.md)。

## 第四轮同条件对照

三个回测窗口从 2020 年 4 月、7 月、10 月的第一天开始。各方案使用最近 730 天的训练范围，结果为逐窗等权平均。下表列出骨干对照，TiDE 工单和峰谷消融的完整结果见[实验总报告](REPORT.md)。

| 模型 | RMSE（kW） | MAE（kW） | MAPE |
|---|---:|---:|---:|
| LightGBM | 15,634 | 10,318 | 7.10% |
| XGBoost | 15,793 | 10,382 | 7.12% |
| CatBoost | 16,565 | 10,209 | 7.03% |
| 小型 TiDE | 18,029 | 11,628 | 7.82% |
| TCN 加外生变量 | 20,004 | 14,116 | 9.02% |

[完整指标 CSV](experiments/round4/benchmark/metrics.csv) · [逐轮回测曲线](experiments/round4/benchmark/curves.png)

项目公开包提供实验汇总和确定性合成示例。实测负荷、工单明细、逐点预测、权重和运行环境由数据持有方在本地管理。九月预测任务的目标值为空，表内指标来自历史回测。

## 节假日特征实验

在第四轮 TiDE 工单版上加入是否放假、是否调休上班和假期日序，三个窗口的 RMSE 均改善，平均从 17,719 降至 **15,666 kW**。LightGBM 也测试了同组特征。各方案继续使用 730 天训练历史、300 轮和最终权重。

| 模型 | 原版 RMSE（kW） | 加节假日 RMSE（kW） | 相对自身改善 |
|---|---:|---:|---:|
| TiDE 工单版 | 17,719 | **15,666** | 11.59% |
| LightGBM | 15,634 | **13,302** | 14.92% |

加节假日的 TiDE 相对原 LightGBM，平均 RMSE 高 0.21%，MAE 低 6.18%。三窗单种子开发结果仍需更多历史窗口验证。

[节假日实验报告](experiments/holiday_calendar/report.md) · [对比图](experiments/holiday_calendar/comparison.png) · [日历特征代码](holiday_experiment/features.py) · [放假安排与来源](holiday_experiment/calendar.json)

## 代码入口

| 功能 | 入口 |
|---|---|
| 时间对齐与质量审计 | [src/data_audit.py](src/data_audit.py) |
| 时间切分与误差指标 | [src/validation_protocol.py](src/validation_protocol.py) |
| 基线与特征 | [baselines/](baselines/) |
| 第三轮模型比较 | [systematic/](systematic/) |
| 第四轮同历史对照与消融 | [round4/](round4/) |
| 节假日特征与训练 | [holiday_experiment/](holiday_experiment/) |
| 合成数据演示 | [scripts/demo.py](scripts/demo.py) |
