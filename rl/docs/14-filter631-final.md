# 14 · Filter631最终对照与默认模型决策

日期：2026-12-12。本文收口Filter631训练、promo90和450题held-out；公共集未参与训练、选点或本次默认模型判断。

## 1. 冻结设计与归因边界

Filter631和原R1均从C1@400继续训练300个计划步，使用纯二元奖励、动态采样、G=3、768-token训练预算及相同共享判分代码。Filter631只把原1410题池替换为C1当前策略审计得到的631题子集，并相应改变奖励插件的数据路径。

- 原R1@300是同300步的数据池对照；等计划步数不等于等生成量或等算力。
- Filter631@300与C1@400还相差300步继续训练，不能把全部差值归因于过滤。
- 本轮只有一个训练种子，没有独立RSI与等算力普通GRPO的机制对照。

## 2. 训练与promo90结果

训练完成300/300步，三机`EXIT:0`，checkpoint 100/200/300及日志均已归档。

| 训练诊断（前300步） | 原R1 | Filter631 | 变化 |
|---|---:|---:|---:|
| 实际非零更新 | 212 | 263 | +51 |
| 零梯度步 | 88 | 37 | −51 |
| 观测训练墙钟 | 6h25m56s | 4h57m19s | −22.96% |
| rank-2接受回答平均长度 | 398.70 | 345.52 | −13.34% |

这些指标支持“本run有效更新更多、观测成本更低”，但rank-2接受长度不含DS拒绝rollout，墙钟也不是等算力测量。

promo90同300步对照：Filter631 avg@3为88.15%，原R1为80.00%，差**+8.15pp [+2.22,+14.07]**；token减少23.52%，截断17→1。pass相同，rep0 McNemar不显著。promo90只作冻结选择集证据，不替代held-out。

## 3. 450题held-out最终结果

三臂均使用冻结`lockbox/q38_eval.py`、H0-core、avg@3、768 tokens、无工具、无格式重试；原始回答只保留在git之外。

| 模型 | avg@3 | pass@3 | parse fail | 三次全错 | 三次全对 |
|---|---:|---:|---:|---:|---:|
| C1@400 | 85.33% | 96.44% | 0.96% | 16 | 319 |
| 原R1@300 | 86.52% | 95.11% | 2.67% | 22 | 337 |
| **Filter631@300** | **88.89%** | **96.89%** | **0.74%** | **14** | **348** |

### 3.1 同300步数据池对照：Filter631 − 原R1@300

- avg@3：**+2.37pp [+0.37,+4.44]**；rep0错→对43、对→错23，McNemar **p=0.01866**。
- pass@3：+1.78pp；仅Filter可解12题、仅原R1可解4题，p=0.0768，**不显著**。
- C/T/F/W净贡献：T +1.19pp、F +0.15pp、W +1.04pp；截断34→8。
- completion token：494769→399842，**减少19.19%**；平均366.50→296.18 tokens。

### 3.2 相对前默认模型：Filter631 − C1@400

- avg@3：**+3.56pp [+1.56,+5.56]**；rep0 McNemar p=0.590，pass变化p=0.774。
- C/T/F/W净贡献：T +0.07pp、F +0.22pp、W +3.26pp；截断均为8。
- completion token：431973→399842，**减少7.44%**；平均319.98→296.18 tokens。

avg的配对bootstrap区间与rep0单轮检验回答不同问题，显著性不要求一致。pass@3在两组对照中均未达到显著。

## 4. 公共集外部验证（完成后补记）

公共集未参与训练、checkpoint选择或内部默认决策；以下是在内部决策冻结后执行的外部验证。两臂使用相同默认vLLM后端、共享冻结判分器、H0-core、无工具、三轮配对协议。C1的MATH@1536归档在node3复跑后，9个输入、判分及原始回答文件的SHA256全部一致。

| 公共集 | C1@400 avg@3 | Filter631@300 avg@3 | 差值及95% CI | rep0 McNemar |
|---|---:|---:|---:|---:|
| GSM8K，1319×3@768 | 80.44% | **83.04%** | **+2.60pp [+1.36,+3.84]** | **p=0.01904** |
| MATH-500，500×3@1536 | 57.53% | **60.80%** | **+3.27pp [+0.80,+5.80]** | **p=0.03631** |

- pass@3：GSM 91.28%→92.12%，p=0.294；MATH 72.00%→73.40%，p=0.494，均不显著。
- C/T/F/W净贡献：GSM为T −0.05pp、F +0.45pp、W **+2.20pp**；MATH为T +0.07pp、F 0.00pp、W **+3.20pp**。两套公共集的avg增益均主要来自可解析数学错误净减少。
- completion token总量：GSM减少**2.28%**，MATH减少**1.03%**。公共集成本降幅小于450题held-out的7.44%，不能混用不同数据集的百分比。
- 统计文件：`public-comparison-{gsm8k,math500}-Filter631-vs-C1*`及对应transitions/cost文件；MATH文件名显式标记`len1536`。

## 5. 决策

1. **Filter631@300保持当前默认模型**，适用范围包括已冻结的450题内部协议及本次GSM8K/MATH公共协议；adapter为：
   `output/q38-mg-q25-grpo-rsi-r1-filter631-ds300-20261211-232348/v0-20261212-072439/checkpoint-300`。
   内部同300步held-out avg区间为正、rep0显著且token减少；后续公共验证也在两套avg指标上显著优于C1，且token总量未增加。
2. **C1保留为公共对照基线，不再保留“Filter尚未公共评测”的限制。**公共结果支持本run在当前协议下优于C1，但pass差异不显著，也不是官方榜单或多种子普遍优势证明；历史C1/R1报告不改写。
3. **Len512计划取消。**该臂从未训练或评测，不再排队，也不纳入后续默认模型路线。Filter已经在不增加长度奖励项的情况下减少token和截断；原配置与奖励脚本仅保留作未运行历史记录，避免误启动。
4. 结论仅限于本次单种子、当前数据池和已评测协议。可以称“本run过滤池模型在内部及两套公共avg指标上更好”，不能宣称独立RSI机制普遍优于普通GRPO。

## 6. 证据索引

- 训练成本：`rl/results/rsi-r1-filter631-training-cost.json`
- promo90：`rl/results/rsi-r1-filter631-promo90-vs-R1-at300.json`及对应cost/transitions
- held-out同300步：`rl/results/rsi-r1-filter631-heldout-vs-R1-at300.json`及对应cost/transitions
- held-out相对C1：`rl/results/rsi-r1-filter631-heldout-vs-C1.json`及对应cost/transitions
- GSM公共验证：`rl/results/public-comparison-gsm8k-Filter631-vs-C1.json`及对应cost/transitions
- MATH公共验证：`rl/results/public-comparison-math500-Filter631-vs-C1-len1536.json`及对应cost/transitions
- 公共输入与结果manifest：`rl/results/public-filter631-evaluation-manifest.json`
- 输入、原始文件哈希：`rl/results/rsi-r1-filter631-evaluation-manifest.json`
- 默认模型指针：`rl/results/current-default-model.json`
- 冻结配置：`rl/experiments/q25-grpo-rsi-r1-filter631-ds300.conf`
