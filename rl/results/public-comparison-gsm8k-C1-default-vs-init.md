# GSM8K C1默认后端 vs init（正式同后端配对）

n=1319，avg@3，H0-core，无工具；bootstrap按题配对，McNemar使用rep0。

| 臂 | avg@k | pass@k | 三次全错 | 三次全对 |
|---|---:|---:|---:|---:|
| init | 73.16% | 89.54% | 138 | 721 |
| C1-default | 80.44% | 91.28% | 115 | 899 |

**C1-default − init：+7.28pp，95% CI [+5.69, +8.82]pp；McNemar p=1.992e-08。**

rep0：基线错→候选对 180，基线对→候选错 88；pass@3：仅候选可解 67，仅基线可解 44。
