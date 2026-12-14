# rl/ · GRPO数学能力归因：当前结论与证据入口

> 研究问题：GRPO提高的是可解析格式、平均数学正确率，还是可解题覆盖？
> 本README只汇总**当前有效判断**；历史实验保留用于追溯，不与新结论混用。

## 1. 当前结论总表

| 研究问题 | 当前回答 | 证据强度与边界 | 证据入口 |
|---|---|---|---|
| 内部未见题上，纯二元C1是否优于多分量v2 | **是**。450 held-out avg +4.00pp [+1.48,+6.52]；同400步仍+3.33pp | 同协议配对显著；但只有单训练种子，动态采样导致生成量/算力不完全相同 | [13综合报告](docs/13-c1-multidimensional-report.md)、[结果索引](results/README.md) |
| MATH-500上是否有数学能力改善 | **相同1536 tokens、2048上下文下，C1相对v2和Init的avg均显著提高；两项pass@3均不显著。C1实际completion token多约28%，不是等实际成本提升。** | C1−v2 avg +4.60pp [+1.87,+7.33]、rep0 p=0.0304、W +4.73pp、token +28.21%；C1−Init avg +7.40pp [+4.87,+9.93] | [C1−v2](results/public-comparison-math500-C1-vs-v2-len1536.json)、[C1−Init](results/public-comparison-math500-init-C1-len1536.json)、[综合报告](docs/13-c1-multidimensional-report.md#5-math-500当前数学证据) |
| MATH的avg与pass为何不同 | avg提升覆盖所有科目，主要表现为已可解题更稳定；中间代数/几何pass零净增，数论pass回退 | 官方subject/level子组分析；探索性、小样本、未做多重比较校正 | [科目/难度数据](results/public-math500-C1-vs-init-len1536-by-type.json) |
| GSM8K上是否有数学与覆盖改善 | **有**。C1−Init avg +7.28pp、W +2.38pp、pass +1.74pp；C1−v2 avg +3.29pp、pass +2.50pp | 默认后端三轮配对均显著；C1−Init仍有较大格式成分；FlashInfer只作独立重复 | [13综合报告](docs/13-c1-multidimensional-report.md)、[GSM证据](results/public-comparison-gsm8k-C1-default-vs-init.json) |
| 格式与数学能否混为一谈 | **不能**。GSM的C1−Init总增益中格式项更大；MATH-1536的净增益以W数学项为主 | W是保守的直接数学证据，不覆盖T/F回答内部可能存在的正确推理 | [归因方法](docs/02-attribution-method.md)、[MATH分解](results/public-comparison-math500-init-C1-len1536.json) |
| R1继续训练是否有效 | **未确认有效，停止R2。**R1@400在held-out avg +1.41pp但不显著、pass −0.89pp；GSM avg −0.81pp；MATH avg +2.33pp但区间触及0且rep0/pass不显著 | 新增400步、累计800步；选中点训练8h49m，完整500步选点运行11h15m；已恢复实际非零更新278/400与344/500，精确全局训练token仍缺失；无等算力非RSI对照 | [R1最终报告](docs/13-c1-multidimensional-report.md)、[结果索引](results/README.md) |
| Filter631是否成为默认模型 | **成为当前内部及已评测公共协议默认模型。**同300步held-out avg +2.37pp [+0.37,+4.44]；公共GSM avg +2.60pp [+1.36,+3.84]、MATH@1536 avg +3.27pp [+0.80,+5.80] | 单种子；等步数不等算力；pass不显著；公共集未参与训练或选点，C1保留为公共对照基线 | [Filter最终报告](docs/14-filter631-final.md)、[默认模型指针](results/current-default-model.json) |
| 3B共享初始化下verl与ms-swift有何差异 | **同500步公共精度无显著差异。**ms−verl：GSM +0.81pp、MATH +1.27pp；ms@400观测最高（80.44%/57.53%），verl@500为77.31%/55.20% | 单种子；ms@400对verl@500不是同步数比较；不能据400→500改善直接外推700步；不改变Filter631默认模型 | [15后端对照报告](docs/15-q25-3b-verl-msswift-comparison.md)、[机器可读汇总](results/q25-3b-c1-pp3-backend-comparison.json) |

## 2. 当前有效实验结果

### 2.1 内部450题held-out：768-token实验仍然有效

公共MATH-500@768的弃用**不影响内部held-out实验**。内部450题与训练池零重叠，是独立主验证。

| 臂 | avg@3 | pass@3 | parse fail | 数学净贡献(vs init) |
|---|---:|---:|---:|---:|
| Init（共享一步SFT） | 69.63% | 89.56% | 12.89% | — |
| v1（旧配方） | 78.00% | 92.00% | 2.52% | −0.74pp |
| B1（关闭动态采样） | 77.70% | 89.56% | 0.74% | −1.93pp |
| v2（多分量+DS） | 81.33% | 93.11% | 0.44% | +0.81pp |
| **C1（纯二元+DS）** | **85.33%** | **96.44%** | 0.96% | **+4.67pp** |
| **Filter631@300（当前默认）** | **88.89%** | **96.89%** | **0.74%** | 见14，不与本列跨协议混算 |
| 27B参照 | 98.59% | 99.33% | 1.33% | — |

C1−v2 +4.00pp [+1.48,+6.52]，rep0 McNemar p=0.0021；C1@400−v2@400为
+3.33pp [+0.81,+5.85]。这些结论只覆盖当前内部题库和单训练种子。

### 2.2 MATH-500：相同最大生成长度上限和上下文配置下的三臂对照

| 模型 | avg@3 | pass@3 | parse fail | completion tokens均值 |
|---|---:|---:|---:|---:|
| Init-1536 | 50.13% | 69.40% | 5.20% | 473.6 |
| v2-1536 | 52.93% | 69.40% | 0.60% | 473.3 |
| **C1-1536** | **57.53%** | **72.00%** | **2.33%** | 606.8 |

C1−v2：avg **+4.60pp [+1.87,+7.33]**，rep0 p=0.0304；W **+4.73pp**。
pass只+2.60pp（46道仅C1可解、33道仅v2可解），p=0.1766，不显著；C1实际token多28.21%。

C1−Init：avg **+7.40pp [+4.87,+9.93]**，rep0 p=0.000125；W **+4.53pp [+2.20,+6.87]**。
pass只+2.60pp（45道仅C1可解、32道仅Init可解），p=0.1711，不显著。
相同最大生成长度上限和上下文配置不代表相同实际成本：C1 completion token总量较Init多28.12%。

题型上，Counting & Probability avg +16.67pp、Precalculus +10.12pp、Algebra +7.80pp；
但Intermediate Algebra和Geometry的pass净变化均为0，Number Theory为−1.61pp。
Level 3的pass为−1.90pp、Level 4为0。故当前结论是**平均数学作答质量提高，覆盖扩大尚不显著**。

### 2.3 GSM8K：数学项和覆盖均提高，但格式收益不能忽略

| 模型 | avg@3 | pass@3 |
|---|---:|---:|
| Init | 73.16% | 89.54% |
| v2 | 77.15% | 88.78% |
| **C1默认后端** | **80.44%** | **91.28%** |

- C1−Init：avg +7.28pp [+5.69,+8.82]，W +2.38pp [+1.06,+3.66]，F +5.00pp；
  pass +1.74pp，p=0.0363。即数学改善显著，但格式恢复贡献更大。
- C1−v2：avg +3.29pp [+1.87,+4.65]，W +3.11pp；pass +2.50pp，p=0.00246。
- FlashInfer独立重复方向一致，但不与默认后端逐回答混合。

GSM8K均为算术应用题，与1410训练池的分数、百分比、折扣、平均数、行程、鸡兔同笼、
面积、连乘和gcd/lcm模板更接近。这是题型一致性的机制解释，不是单独的因果干预证明。

### 2.4 R1@400最终验证：未确认继续训练有效，停止R2

R1从C1@400继续，五个checkpoint仅由promo 40选点；R1@400以90.0%入选，随后才运行以下最终验证。
新增400步、沿该轨迹累计800步，公共集和450 held-out均未参与训练或选点。

| 数据集 | C1@400 avg / pass@3 | R1@400 avg / pass@3 | R1−C1 avg [95% CI] | pass变化 / p |
|---|---:|---:|---:|---:|
| held-out 450 | 85.33% / 96.44% | 86.74% / 95.56% | +1.41pp [−0.81,+3.70] | −0.89pp / 0.523 |
| GSM8K默认后端 | 80.44% / 91.28% | 79.63% / 90.52% | −0.81pp [−2.07,+0.48] | −0.76pp / 0.348 |
| MATH-500@1536 | 57.53% / 72.00% | 59.87% / 74.00% | +2.33pp [0.00,+4.67] | +2.00pp / 0.268 |

- held-out的W数学项净贡献+2.30pp，但T截断为−1.04pp；截断8→32次，parse fail 0.96%→2.37%。
- GSM的W为−0.76pp；MATH的W为+2.27pp，但MATH avg区间下限触及0，rep0 p=0.4215，不能称为稳健显著提升。
- R1公共评测实际completion token相对C1增加：GSM **+7.66%**、MATH **+9.15%**。
- R1@400训练墙钟8h49m；为比较五个候选实际跑满500步，总墙钟11h15m。
  本地已恢复末级日志：完整500步实际非零更新344步，选中点前400步为278步；全局精确训练生成token仍缺失。

**结论：MATH有正向信号，但held-out与GSM未确认提升，held-out/GSM的pass还出现数值回退。
本轮只能判定“未确认继续训练有效”，按预定规则停止R2；不能宣称RSI机制优于直接连续GRPO。**

### 2.5 Filter631@300：当前默认模型

Filter631与原R1同从C1@400继续300步，只改变训练池及相应奖励插件数据路径。450 held-out上，
Filter avg@3 **88.89%**、pass@3 **96.89%**；同300步相对原R1 avg **+2.37pp [+0.37,+4.44]**、
rep0 p=0.01866，token **−19.19%**。相对C1 avg **+3.56pp [+1.56,+5.56]**、token **−7.44%**。
两组pass差异均不显著，且等步数不等于等算力。

因此[Filter631@300保持当前默认](results/current-default-model.json)，C1保留为公共对照基线。
公共外部验证已完成：GSM8K avg **+2.60pp [+1.36,+3.84]**、rep0 p=0.01904；
MATH@1536 avg **+3.27pp [+0.80,+5.80]**、rep0 p=0.03631，token分别减少2.28%和1.03%。
两套公共集pass差异均不显著，公共集未参与训练或选点。Len512计划已由用户取消且从未训练。
完整训练诊断、公共验证、C/T/F/W和证据边界见
[14 Filter631最终报告](docs/14-filter631-final.md)。

## 3. 历史、弃用与不能推出的结论

1. **公共MATH-500@768不进入当前正式报告的数学能力结论**，原始统计、回答、转移和审计仅在
   [results归档索引](results/README.md)中保留。
2. [12公共验证](docs/12-public-external-validation.md)是**Init/v2历史阶段记录**；
   当前C1公共结论以[13](docs/13-c1-multidimensional-report.md)为准。
3. 1410是训练候选池，含实际训练消费题，不冒充纯未见验证；公共结果也不是官方榜单。
4. 所有训练消融为单种子，步数相同不等于生成token或算力相同。
5. R1相对C1@400的新增步数就是选中的R1步数k；若选500，新增500而非100。
   没有等算力非RSI对照时，只能声称“继续训练后是否提高”，不能把全部收益归因于RSI机制。

## 4. 文档归类：当前报告与历史记录

编号是时间顺序，不表示所有旧结论仍是当前结论。

| 类别 | 文档 | 当前角色 |
|---|---|---|
| 问题与方法 | [01](docs/01-truncation-accident-and-question.md)、[02](docs/02-attribution-method.md) | 方法和问题来源仍有效 |
| 基线与参照 | [03](docs/03-grpo-v1-format-only.md)、[04](docs/04-27b-saturation.md) | 历史基线；只代表各自模型和协议 |
| 主配方、审计与泛化 | [05](docs/05-literature-recipe-v2.md)、[06](docs/06-per-problem-audit.md)、[07](docs/07-pool-generalization.md) | v2阶段证据；不能替代C1当前结果 |
| 消融、奖励与负面结果 | [08](docs/08-ablation-B-and-D.md)、[09](docs/09-c2-training-complete.md)、[10](docs/10-c1-binary-reward.md)、[11](docs/11-ablation-archive.md) | 配方证据与限制；C2无450结论 |
| 公共验证与当前综合 | [12](docs/12-public-external-validation.md)、[13](docs/13-c1-multidimensional-report.md)、[14](docs/14-filter631-final.md) | **12为Init/v2历史记录；13为C1/R1入口；14为Filter最终对照与默认模型决策** |
| 3B后端对照 | [15](docs/15-q25-3b-verl-msswift-comparison.md) | 共享初始化、PP3/TP1下ms-swift与verl的400/500步公共结果、成本与续训边界 |

阅读路径：当前结论看本README、13、14和15；方法看01/02；消融与复现看11；
任何具体数字都通过[results/README](results/README.md)追溯统计、分解、成本和manifest。

## 5. 实验报告统一结构

后续新报告及现有报告修订时，按同一顺序组织，避免过程、结论和机制假设混杂：

1. **研究问题**：要回答什么。
2. **实验设计**：改变什么、控制什么、如何选择checkpoint。
3. **核心结果**：直接观察到的数据和不确定性。
4. **原因分析**：区分直接证据与机制假设。
5. **结论**：只回答数据支持的问题。
6. **局限性**：不能证明什么、负面结果和成本。
7. **证据索引**：配置、比较JSON、转移、成本、manifest和日志位置。

## 6. 目录与复现

```text
docs/         研究报告；13是C1/R1综合入口，14是Filter最终对照与默认决策
experiments/  训练配置、变量和checkpoint选择所需参数
results/      数据证据；先读results/README.md按结论追溯
scripts/      评测、配对统计、C/T/F/W、信号审计和题流恢复工具
```

关键脚本：`q38_eval.py`（冻结评测）、`compare_paired_evals.py`（配对统计）、
`analyze_transitions.py`（C/T/F/W）、`run_public_eval.sh`（可恢复公共评测）、
`recover_accepted_training_sets.py`（post-DS题流恢复）、`analyze_rsi_signal.py`（当前策略信号）。

环境为ms-swift Megatron PP3三机训练与vLLM rollout分离。数据为frozen_academic_v1：
1500题中probe 50、promo 40、训练候选1410，held-out 450与训练零重叠。
公共集使用固定转换和SHA256；原始回答不进入git。完整500步v2/C1/C2分别接受
388/385/389道唯一题，恢复材料见`results/recovered-training-logs/`。
