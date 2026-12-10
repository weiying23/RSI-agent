# GSM8K：C1 FlashInfer对照v2（待默认后端复核）

n=1319，avg@3，H0-core，无工具；bootstrap按题配对，McNemar使用rep0。

| 臂 | avg@k | pass@k | 三次全错 | 三次全对 |
|---|---:|---:|---:|---:|
| v2 | 77.15% | 88.78% | 148 | 827 |
| C1-FlashInfer | 79.98% | 90.90% | 120 | 892 |

**C1-FlashInfer − v2：+2.83pp，95% CI [+1.36, +4.30]pp；McNemar p=0.003587。**

rep0：基线错→候选对 143，基线对→候选错 97；pass@3：仅候选可解 67，仅基线可解 39。
