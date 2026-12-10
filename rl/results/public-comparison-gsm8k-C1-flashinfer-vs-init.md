# GSM8K：C1 FlashInfer对照init（待默认后端复核）

n=1319，avg@3，H0-core，无工具；bootstrap按题配对，McNemar使用rep0。

| 臂 | avg@k | pass@k | 三次全错 | 三次全对 |
|---|---:|---:|---:|---:|
| init | 73.16% | 89.54% | 138 | 721 |
| C1-FlashInfer | 79.98% | 90.90% | 120 | 892 |

**C1-FlashInfer − init：+6.82pp，95% CI [+5.33, +8.29]pp；McNemar p=1.643e-07。**

rep0：基线错→候选对 177，基线对→候选错 91；pass@3：仅候选可解 57，仅基线可解 39。
