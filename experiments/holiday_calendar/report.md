# 节假日特征对照

正式对照。训练轮数为 300，无早停。采用最后一轮预测。

使用中国大陆全国性放假和调休安排作为项目假设。输入包含是否放假、是否补班、假期日序，按通知公布日期筛选。

| 模型 | 窗口 | 原配置 RMSE | 加日历 RMSE | RMSE 变化 |
|---|---|---:|---:|---:|
| lightgbm | development_20200401 | 9,389.82 | 10,178.70 | +8.40% |
| lightgbm | development_20200701 | 17,456.97 | 17,305.97 | -0.87% |
| lightgbm | development_20201001 | 20,054.13 | 12,420.63 | -38.06% |
| tide2_event | development_20200401 | 10,651.50 | 9,512.67 | -10.69% |
| tide2_event | development_20200701 | 16,132.55 | 15,809.47 | -2.00% |
| tide2_event | development_20201001 | 26,373.73 | 21,675.52 | -17.81% |

[分窗指标](window_metrics.csv) · [均值](summary.csv) · [按日历分组误差](by_calendar_group.csv)

![分窗对照](comparison.png)
