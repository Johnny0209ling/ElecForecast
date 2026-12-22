# 运行与复现

## 环境

项目使用 Python 3.12。依赖由 [requirements.txt](requirements.txt) 提供。可以用 Python 的 `venv`，也可以在仓库根目录使用 [environment.yml](environment.yml)。

```powershell
conda env create --file environment.yml
conda run -n elecforecast python -m scripts.demo
```

已经建好虚拟环境时，也可以直接执行以下命令。

```powershell
.\.venv\Scripts\python.exe -m scripts.demo
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m unittest baselines.tests baselines.tests_cpu -v
```

## Notebook

安装项目依赖后，在仓库根目录启动 JupyterLab。

```powershell
.\.venv\Scripts\python.exe -m pip install jupyterlab ipykernel
.\.venv\Scripts\python.exe -m jupyterlab
```

在 [notebooks](notebooks/) 中按编号打开文件，选择项目的 Python 3.12 内核，重启内核并运行全部单元。也可在 VS Code 中选择同一虚拟环境。工作目录可以是项目根目录或 notebooks 目录。

第一本按 [数据配置](configs/data_audit.json) 查找六份附件，缺少附件时跳过原始数据检查。其余计算直接读取仓库中的配置和实验结果。三本均不依赖本地批次目录，不重新训练或覆盖结果。需要重新训练时，按[第五轮复现说明](round5/README.md)执行。

## 合成数据演示

演示调用正式的数据审计、验证协议与预测指标，用同周参照和 Ridge 在一个历史窗口回测，再为未来日期各预测一次。每次调用生成独立的 `outputs/demo/<id>/` 目录。

| 输出 | 内容 |
|---|---|
| `synthetic_data/` | 按输入格式生成的负荷、天气和工单 |
| `audit/`、`protocol/` | 数据对齐、质量检查、回测窗口及校验清单 |
| `forecasts/*_prediction.csv` | 每个模型与窗口各 960 点 |
| `forecasts/*_extrema.csv` | 每个模型与窗口各 10 天的峰谷和出现时刻 |
| `forecasts/demo_scores.csv` | 历史回测得分和未来窗口的真值覆盖 |

## 使用自有数据运行基线

1. 按[数据接口](data/README.md)准备输入，配置 [configs/data_audit.json](configs/data_audit.json)，执行 `python -m src.data_audit --config configs/data_audit.json`。
2. 在 [configs/validation_protocol.json](configs/validation_protocol.json) 中将 `audit_run` 指向这次审计，核对历史和目标日期，执行 `python -m src.validation_protocol --config configs/validation_protocol.json`。
3. 在 [baselines/config_cpu_compare_300.json](baselines/config_cpu_compare_300.json) 中填写新生成的 `protocol_run` 及对应开发窗口，执行 `python -m baselines.launch_cpu --config baselines/config_cpu_compare_300.json`。

## 第四轮三种子对照

无需训练即可查看 [结果阅读说明](experiments/main_comparison/README.md)、[报告](experiments/main_comparison/report.md)、[曲线数据](experiments/main_comparison/curves.csv) 和 [PDF](experiments/main_comparison/comparison.pdf)。训练与报告代码在 [main_comparison/](main_comparison/)。

在已备齐原始数据、审计产物、第四轮与节假日等上游产物的本地完整工作区，使用以下入口。先核对 [plan.json](main_comparison/plan.json) 中的来源批次路径。

```powershell
python -m main_comparison.launch --smoke
python -m main_comparison.launch
# 原批次进程已退出时恢复，不重复启动
python -m main_comparison.launch --resume <run_id>
```

运行器会核对代码、库版本及来源预测指纹。仅克隆公开包时缺少真实数据和私有上游产物，不能直接重放该历史训练批次；请使用前述合成示例验证环境。公开包未包含权重，完整本地工作区该批次仅保留第四轮节假日版权重。

## 正式十天预测

在项目根目录运行以下命令，使用 EH-TiDE 生成正式预测。

```powershell
python -m round5.run --protocol-run <本机验证协议目录> --forecast
```

该模式固定 seed 42、第 300 轮和 2021 年 9 月 1—10 日窗口；正式期没有实测标签，不报告误差。运行批次会在 `outputs/round5/` 下生成提交文件、960 点逐点预测、10 天日峰谷和冻结设置。

已完成批次与交付文件的说明见[正式预测归档](experiments/final_prediction/README.md)，包括原始提交模板格式、逐点 CSV 和日极值 CSV。

## 历史实验范围

节假日模型的入口为 `python -m holiday_experiment.run`，短程检查入口为 `python -m holiday_experiment.run --smoke`。该运行器从第四轮批次加载模型设置和原版预测，执行前需备齐其所引用的本地上游产物。默认路径见 [run.py](holiday_experiment/run.py) 中的 `PARENT`。

[calendar.json](holiday_experiment/calendar.json)记录 2018—2021 年全国性放假、调休及官方通知链接。每个训练样本按自己的预测起点筛选已经公布的安排。元旦等跨年假期和 2019 年劳动节、2020 年春节的调整均按公告版本处理。日历区域是对数据所在地的项目假设。

查看模型对照无需启动训练，直接打开[节假日结果](experiments/holiday_calendar/report.md)即可。只有新生成的特征投影参数以零初始化，原有 TiDE 骨干初始化保持与第四轮相同。LightGBM 使用三列追加输入，TiDE 通过线性映射把日历信息并入二维投影。

[实验结果](experiments/README.md)与[项目报告](REPORT.md)可直接用于检查已完成批次的结论。第二至第四轮的运行器保留了原批次的完整性检查。它们依赖本地的审计、基线和前一轮产物，校验配置、预测及文件指纹。仅克隆仓库可执行这里的合成示例和测试。重放真实历史实验还需持有授权数据及对应的上游产物或重建它们。
