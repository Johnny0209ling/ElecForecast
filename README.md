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

三个模型比较窗口从 2020 年 4 月、7 月、10 月的第一天开始。各方案使用最近 730 天的训练范围，结果为逐窗等权平均。以下为已完成的骨干对照。TiDE 工单和峰谷消融在本次整理时仍在运行。

| 模型 | RMSE（kW） | MAE（kW） | MAPE |
|---|---:|---:|---:|
| LightGBM | 15,634 | 10,318 | 7.10% |
| XGBoost | 15,793 | 10,382 | 7.12% |
| CatBoost | 16,565 | 10,209 | 7.03% |
| 小型 TiDE | 18,029 | 11,628 | 7.82% |
| TCN 加外生变量 | 20,004 | 14,116 | 9.02% |

[完整指标 CSV](experiments/round4/benchmark/metrics.csv) · [逐轮回测曲线](experiments/round4/benchmark/curves.png)

项目公开包提供实验汇总和确定性合成示例。实测负荷、工单明细、逐点预测、权重和运行环境由数据持有方在本地管理。九月预测任务的目标值为空，表内指标来自历史回测。

## 代码入口

| 功能 | 入口 |
|---|---|
| 时间对齐与质量审计 | [src/data_audit.py](src/data_audit.py) |
| 时间切分与误差指标 | [src/validation_protocol.py](src/validation_protocol.py) |
| 基线与特征 | [baselines/](baselines/) |
| 第三轮模型比较 | [systematic/](systematic/) |
| 第四轮同历史对照与消融 | [round4/](round4/) |
| 合成数据演示 | [scripts/demo.py](scripts/demo.py) |
