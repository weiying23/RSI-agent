# GSM8K C1跨后端聚合一致性（非正式能力比较）

n=1319，avg@3，H0-core，无工具；bootstrap按题配对，McNemar使用rep0。

| 臂 | avg@k | pass@k | 三次全错 | 三次全对 |
|---|---:|---:|---:|---:|
| C1-FlashInfer | 79.98% | 90.90% | 120 | 892 |
| C1-default | 80.44% | 91.28% | 115 | 899 |

**C1-default − C1-FlashInfer：+0.45pp，95% CI [-0.83, +1.74]pp；McNemar p=0.7373。**

rep0：基线错→候选对 114，基线对→候选错 108；pass@3：仅候选可解 54，仅基线可解 49。
