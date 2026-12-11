# R1@400 vs C1@400 on GSM8K (default backend)

n=1319，avg@3，H0-core，无工具；bootstrap按题配对，McNemar使用rep0。

| 臂 | avg@k | pass@k | 三次全错 | 三次全对 |
|---|---:|---:|---:|---:|
| C1@400 default backend | 80.44% | 91.28% | 115 | 899 |
| R1@400 default backend | 79.63% | 90.52% | 125 | 880 |

**R1@400 default backend − C1@400 default backend：-0.81pp，95% CI [-2.07, +0.48]pp；McNemar p=1。**

rep0：基线错→候选对 99，基线对→候选错 100；pass@3：仅候选可解 41，仅基线可解 51。
