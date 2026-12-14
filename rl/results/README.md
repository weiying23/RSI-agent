# rl/results/ · 结论—证据索引

本目录保存机器可读结果，而不是让文件名本身承担叙事。先按结论查本表，再进入JSON/MD。
原始模型回答保留在git之外的`rsi-q38/eval*`；manifest记录输入、输出哈希和恢复位置。

## 1. 当前有效结论

| 研究问题 | 当前结论 | 主统计 | 分解/成本 | 输入与审计 |
|---|---|---|---|---|
| 内部未见题上C1是否优于v2 | 是；450 held-out avg +4.00pp [+1.48,+6.52]，单训练种子 | [C1−v2](final-comparison-q25-C1-binary-vs-v2.json)、[同400步](comparison-C1-vs-v2-ckpt400.json) | [C/T/F/W](analysis-q25-C1-binary-vs-v2-transitions.json)、[同400步分解](comparison-C1-vs-v2-ckpt400-transitions.json) | [消融档案](../docs/11-ablation-archive.md)、`../experiments/` |
| MATH-500上训练是否带来数学改善 | **相同1536 tokens、2048上下文下，C1−v2 avg +4.60pp [+1.87,+7.33]、rep0 p=0.0304、W +4.73pp；C1−Init avg +7.40pp [+4.87,+9.93]、W +4.53pp。两项pass均不显著；C1相对v2/Init实际token分别多28.21%/28.12%** | [C1−v2](public-comparison-math500-C1-vs-v2-len1536.json)、[C1−Init](public-comparison-math500-init-C1-len1536.json) | [C1−v2分解](public-math500-C1-vs-v2-len1536-transitions.json)、[C1−v2 token](public-math500-C1-vs-v2-len1536-cost.json)、[C1−Init token](public-math500-init-C1-len1536-cost.json)、[科目/难度拆分](public-math500-C1-vs-init-len1536-by-type.json) | [C1−v2 manifest](public-math500-C1-vs-v2-len1536-manifest.json)、[Init manifest](public-math500-init-len1536-manifest.json)、[C1 manifest](public-math500-C1-len1536-manifest.json) |
| GSM8K上C1是否优于Init/v2 | 是；C1−Init avg +7.28pp，W +2.38pp；C1−v2 avg +3.29pp、pass +2.50pp | [C1−Init](public-comparison-gsm8k-C1-default-vs-init.json)、[C1−v2](public-comparison-gsm8k-C1-default-vs-v2.json) | [C1−Init分解](public-gsm8k-C1-default-vs-init-transitions.json)、[C1−v2分解](public-gsm8k-C1-default-vs-v2-transitions.json) | [公共验证方法](../docs/12-public-external-validation.md)、[当前综合报告](../docs/13-c1-multidimensional-report.md) |
| 训练题曝光能否解释全部表现 | 不能简单等同；1410含已训练题，未接受题分层仍有增益，但不是纯未见集 | [1410 C1−v2](pool1410-comparison-C1-vs-v2.json)、[曝光分层](pool1410-training-exposure.json) | [1410转移](pool1410-C1-vs-v2-transitions.json)、[信号审计](rsi-r0-signal-comparison.json) | `recovered-training-logs/`保存原始日志副本、逐步ID和replay审计 |
| R1是否继续提高能力 | **未确认有效，停止R2**。R1@400 held-out avg +1.41pp [−0.81,+3.70]、pass −0.89pp；GSM avg −0.81pp；MATH avg +2.33pp [0.00,+4.67]，rep0/pass不显著 | [held-out](rsi-r1-heldout-R1-at400-vs-C1-at400.json)、[GSM](public-comparison-gsm8k-R1-vs-C1.json)、[MATH](public-comparison-math500-R1-vs-C1-len1536.json) | [held-out分解](rsi-r1-heldout-R1-at400-vs-C1-at400-transitions.json)、[GSM分解](public-gsm8k-R1-vs-C1-transitions.json)、[MATH分解](public-math500-R1-vs-C1-len1536-transitions.json)、[训练成本](rsi-r1-pool1410-training-cost.json)、[恢复训练日志](training-log-archive-q25-grpo-rsi-r1-C1-pool1410-ds500-20261210-083728.json)、[公共token](public-R1-vs-C1-completion-cost.json) | [promo选点](selection-q25-rsi-r1-pool1410.json)、[输入/输出哈希manifest](rsi-r1-evaluation-manifest.json)、[R1配置](../experiments/q25-grpo-rsi-r1-C1-pool1410-ds500.conf) |
| Filter631是否替代默认模型 | **是，限当前已评测协议**。同300步held-out Filter−原R1 avg +2.37pp [+0.37,+4.44]、rep0 p=0.01866、token −19.19%；公共GSM avg +2.60pp [+1.36,+3.84]、MATH@1536 avg +3.27pp [+0.80,+5.80]，两项rep0显著、pass不显著 | [同300步held-out](rsi-r1-filter631-heldout-vs-R1-at300.json)、[相对C1](rsi-r1-filter631-heldout-vs-C1.json)、[GSM](public-comparison-gsm8k-Filter631-vs-C1.json)、[MATH](public-comparison-math500-Filter631-vs-C1-len1536.json) | [同300步分解](rsi-r1-filter631-heldout-vs-R1-at300-transitions.json)、[公共GSM分解](public-gsm8k-Filter631-vs-C1-transitions.json)、[公共MATH分解](public-math500-Filter631-vs-C1-len1536-transitions.json)、[训练诊断](rsi-r1-filter631-training-cost.json) | [最终报告](../docs/14-filter631-final.md)、[内部manifest](rsi-r1-filter631-evaluation-manifest.json)、[公共manifest](public-filter631-evaluation-manifest.json)、[默认模型指针](current-default-model.json) |
| 3B共享初始化下verl与ms-swift后端对照 | **同500步差异不显著**：ms−verl GSM +0.81pp、MATH +1.27pp；ms@400观测最高80.44%/57.53%，verl@500为77.31%/55.20% | [完整机器可读汇总](q25-3b-c1-pp3-backend-comparison.json)，含各臂avg/pass、逐轮结果、全部配对CI/p值与训练诊断 | 同400步ms领先3.66pp/4.73pp且显著；ms@400对verl@500为不同步数比较 | [15后端对照报告](../docs/15-q25-3b-verl-msswift-comparison.md)；源统计SHA256在汇总JSON内，原始回答不进Git |

## 2. 历史结果与弃用边界

| 材料 | 当前用途 | 不能怎样使用 |
|---|---|---|
| 不带`len1536`后缀的`public-comparison-math500-C1-vs-{init,v2}.*`、`public-math500-C1-vs-v2-transitions.json`及其他旧MATH-768比较 | 仅作历史截断/格式诊断 | **不再作为当前MATH数学能力证据**；不能拿C1−v2的768总avg或W代表当前公共数学结论 |
| `public-comparison-math500-C1-len1536-vs-768.*`及对应cost/transitions | 说明增加预算可解除截断 | 不是等预算模型对照，不证明1536的增益来自新数学学习 |
| `public-comparison-gsm8k-v2-vs-init.*`及其他Init/v2公共结果 | 历史阶段配方对照 | 不代表当前C1最佳模型结论 |
| FlashInfer GSM8K结果 | 独立后端重复与稳健性检查 | 不与默认后端逐回答混合配对 |
| `rsi-r1-fixed-replay-interrupted.json` | 记录主动停止的固定重放臂 | 不是完成实验，不进入R1能力结论 |
| 450 held-out的768-token结果 | **仍是当前有效的内部独立实验** | 不因公共MATH-768弃用而被一并弃用 |

## 3. 文件角色

- `public-comparison-*.json/md`：配对avg、pass、CI和McNemar主统计。
- `*-transitions.json`：C/T/F/W逐回答转移与格式/数学分解。
- `*-cost.json`：completion token及分位数；并行运行的墙钟不作独立成本。
- `*-manifest.json`：输入、原始文件和汇总文件哈希；不包含原始回答正文。
- `ablation-status-and-results.json`：机器可读当前状态与主要指标；叙事解释以`../docs/13`为准。
- `recovered-training-logs/`：训练题流恢复和审计，不等于held-out证据。

## 4. 统一统计口径

除明确标注外，公共比较均为H0-core、avg@3、temperature=0.7、top_p=0.9、无工具、无格式重试，
逐题逐轮同种子；bootstrap按题配对5000次，McNemar使用rep0。子组CI未做多重比较校正。

## 5. 在途实验与工程口径（非能力结果）

- [promo90冻结manifest](promo90-selection-set.json)：promo40＋probe50，仅用于未来选点；与held-out及1410训练池的ID、题干重叠均为0，不回溯改写R1的promo40选点。
- [Filter631池manifest](rsi-r1-filter631-pool.json)：556 binary_mixed＋75 all_wrong；全错和随机混合组仍可能零方差，不能预设DS警告归零。
- [机制实验预注册与最终状态](rsi-r1-mechanism-experiment-plan.json)：Filter631已完成内部与公共验证并成为当前默认；Len512计划已由用户取消，从未训练或评测，不再排队。等步数不等于等生成量或等算力。
- [Filter631最终报告](../docs/14-filter631-final.md)及[默认模型指针](current-default-model.json)：默认结论覆盖内部协议和本次已评测公共协议，C1保留为公共对照基线。
- `training-log-archive-*.json`：保存末级训练指标和各rank日志哈希；DS警告按同步rank去重，rank-2接受批次长度不等于全局生成token。
