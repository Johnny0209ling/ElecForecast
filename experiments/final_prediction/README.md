# 正式预测：2021 年 9 月 1—10 日

本目录保存已完成的 2021 年 9 月 1—10 日正式预测交付文件。

模型固定为 Ours（B6），随机种子为 42，训练至第 300 轮，使用截止于 2021 年 8 月 31 日 23:45 的全部可用历史。正式预测不使用回测标签，不计算误差指标。

| 文件 | 内容 |
|---|---|
| [submission.csv](submission.csv) | 保持原测试负荷模板表头、时间文本及编码的正式提交文件，共 960 个预测值 |
| [predictions.csv](predictions.csv) | 标准时间列和对应的逐点预测，共 960 行 |
| [daily_extrema.csv](daily_extrema.csv) | 10 个自然日的预测日最大、最小负荷及出现时刻，并列时取最早时刻 |
| [settings.json](settings.json) | 正式预测的冻结设置，包括模型、种子、轮次、窗口和数据审计来源 |
| [forecast_table.png](forecast_table.png) | 每日平均、最大和最小预测负荷（kW）及峰谷时刻，绿色标出十天内的最高与最低负荷 |
| [forecast_curve.png](forecast_curve.png) | 960 点预测曲线及每日峰谷（MW），1 MW = 1,000 kW |

在项目根目录运行 `python -m round5.forecast_plots` 可从本目录的 CSV 复核峰谷并重新生成两张图，无需重新训练。绘图环境需安装微软雅黑或其他支持的中文字体。

原始运行批次保存在 `outputs/round5/20261220T094838Z_forecast_seed42_65e3507f/`。正式预测代码入口和参数说明见 [Round5 说明](../../round5/README.md)。
