# 27B 768/G6 GRPO（开启thinking）最终结果

训练、rollout、promo与held-out均为`enable_thinking=true`、`max_new_tokens=768`；warm-start对照为同一个一步SFT初始checkpoint。

## Promo（仅用于选择checkpoint）

| 模型 | 准确率 |
|---|---:|
| 初始 | 100.00% |
| GRPO40 | 100.00% |
| GRPO80 | 100.00% |

选择checkpoint-80。

## Held-out avg@3

| 模型 | 准确率 |
|---|---:|
| 初始 | 98.59% |
| GRPO80 | 98.89% |

GRPO−初始：**+0.30pp**，95% CI **[-0.30, +0.96]pp**，McNemar rep0 p=1.0000。

## 训练诊断

平均奖励98.33%；零方差93.75%；平均长度375.11 tokens；6条全部触及768为0/80步；非零梯度5/80步。有效梯度全部来自难度5的三项异分母分数加减，且8条零奖励回答均为768内未完整输出boxed的parse failure，而非完整错误数值。
