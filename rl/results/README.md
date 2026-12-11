# rl/results/ · 结论—证据索引

本目录保存机器可读结果，而不是让文件名本身承担叙事。先按结论查本表，再进入JSON/MD。
原始模型回答保留在git之外的`rsi-q38/eval*`；manifest记录输入、输出哈希和恢复位置。

## 1. 当前有效结论

| 研究问题 | 当前结论 | 主统计 | 分解/成本 | 输入与审计 |
|---|---|---|---|---|
| 内部未见题上C1是否优于v2 | 是；450 held-out avg +4.00pp [+1.48,+6.52]，单训练种子 | [C1−v2](final-comparison-q25-C1-binary-vs-v2.json)、[同400步](comparison-C1-vs-v2-ckpt400.json) | [C/T/F/W](analysis-q25-C1-binary-vs-v2-transitions.json)、[同400步分解](comparison-C1-vs-v2-ckpt400-transitions.json) | [消融档案](../docs/11-ablation-archive.md)、`../experiments/` |
| MATH-500上训练是否带来数学改善 | **相同1536最大生成长度和2048上下文配置下，C1−Init avg +7.40pp [+4.87,+9.93]、W +4.53pp [+2.20,+6.87]；C1实际completion token多28.12%；pass不显著；不能外推为C1−v2结论** | [配对结果](public-comparison-math500-init-C1-len1536.json) | [实际token成本](public-math500-init-C1-len1536-cost.json)、[科目/难度拆分](public-math500-C1-vs-init-len1536-by-type.json) | [Init输入/输出manifest](public-math500-init-len1536-manifest.json)、[C1 manifest](public-math500-C1-len1536-manifest.json) |
| GSM8K上C1是否优于Init/v2 | 是；C1−Init avg +7.28pp，W +2.38pp；C1−v2 avg +3.29pp、pass +2.50pp | [C1−Init](public-comparison-gsm8k-C1-default-vs-init.json)、[C1−v2](public-comparison-gsm8k-C1-default-vs-v2.json) | [C1−Init分解](public-gsm8k-C1-default-vs-init-transitions.json)、[C1−v2分解](public-gsm8k-C1-default-vs-v2-transitions.json) | [公共验证方法](../docs/12-public-external-validation.md)、[当前综合报告](../docs/13-c1-multidimensional-report.md) |
| 训练题曝光能否解释全部表现 | 不能简单等同；1410含已训练题，未接受题分层仍有增益，但不是纯未见集 | [1410 C1−v2](pool1410-comparison-C1-vs-v2.json)、[曝光分层](pool1410-training-exposure.json) | [1410转移](pool1410-C1-vs-v2-transitions.json)、[信号审计](rsi-r0-signal-comparison.json) | `recovered-training-logs/`保存原始日志副本、逐步ID和replay审计 |
| R1是否继续提高能力 | **未确认有效，停止R2**。R1@400 held-out avg +1.41pp [−0.81,+3.70]、pass −0.89pp；GSM avg −0.81pp；MATH avg +2.33pp [0.00,+4.67]，rep0/pass不显著 | [held-out](rsi-r1-heldout-R1-at400-vs-C1-at400.json)、[GSM](public-comparison-gsm8k-R1-vs-C1.json)、[MATH](public-comparison-math500-R1-vs-C1-len1536.json) | [held-out分解](rsi-r1-heldout-R1-at400-vs-C1-at400-transitions.json)、[GSM分解](public-gsm8k-R1-vs-C1-transitions.json)、[MATH分解](public-math500-R1-vs-C1-len1536-transitions.json)、[训练成本](rsi-r1-pool1410-training-cost.json)、[公共token](public-R1-vs-C1-completion-cost.json) | [promo选点](selection-q25-rsi-r1-pool1410.json)、[输入/输出哈希manifest](rsi-r1-evaluation-manifest.json)、[R1配置](../experiments/q25-grpo-rsi-r1-C1-pool1410-ds500.conf) |

## 2. 历史结果与弃用边界

| 材料 | 当前用途 | 不能怎样使用 |
|---|---|---|
| `public-comparison-math500-C1-vs-{init,v2}.*`、`public-math500-C1-vs-v2-transitions.json`及其他旧MATH-768比较 | 仅作历史截断/格式诊断 | **不再作为当前MATH数学能力证据**；不能拿C1−v2的768总avg或W代表当前公共数学结论 |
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
