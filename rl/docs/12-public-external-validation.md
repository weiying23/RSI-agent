# 12 · 公共集外部验证：Init/v2历史阶段记录

> **文档状态：历史结论，不是当前C1公共能力入口。**本文正文只保留Init/v2的GSM8K阶段比较；
> 当前C1结论以[13](13-c1-multidimensional-report.md)为准。
> 公共MATH-500@768因截断严重，不纳入当前数学能力结论；原始结果、回答、转移和审计材料仅保留在`results/`归档。
> 这不影响内部450题held-out的独立768-token实验。

日期：2026-12-10。对象仅为共享一步SFT init与v2 checkpoint-500；**不包含C1/C2**。
所有结果使用自定义固定协议，不与官方排行榜直接比较。

## 1. 研究问题与实验设计

研究问题：v2在内部题库上的提升能否迁移到外部算术应用题，收益来自格式还是数学？

两臂使用Qwen2.5-3B-Instruct、H0-core、无示例、无工具、无格式重试、无投票、no thinking、
768 tokens、temperature=0.7、top_p=0.9；每题三轮，逐轮同种子。v2 checkpoint此前已由promo选择，
公共集不参与选点。GSM8K包含1319题，转换后SHA256为
`00c5a99f5e2ee13e99215cfbd98d934917708f66ea9ed3c49a79459b90ceacfe`，使用冻结numeric判分器。

## 2. GSM8K核心结果

| 模型 | avg@3 | pass@3 | 三轮avg准确率 |
|---|---:|---:|---|
| Init | 73.16% | **89.54%** | 73.24 / 74.00 / 72.25% |
| **v2** | **77.15%** | 88.78% | 76.27 / 77.41 / 77.79% |

v2−Init avg **+3.99pp [+2.48,+5.48]**，rep0 McNemar p=0.0187；pass −0.76pp，p=0.403。

| Init→v2 | 三次全对 | 三次全错 | 仅v2可解 | 仅Init可解 |
|---|---:|---:|---:|---:|
| 题数 | 721→827 | 138→148 | 53 | 63 |

avg提高且三次全对题增加106道，说明稳定性/一致性增强；但pass略降且差异不显著，
不支持外部可解覆盖扩大。

## 3. 原因分解：该阶段收益主要来自格式

| T净贡献 | F净贡献 | W净贡献 | 总avg差值 |
|---:|---:|---:|---:|
| +0.03pp | **+4.40pp** | **−0.43pp** | +3.99pp |

- parse fail：7.40%→1.62%。
- F→C为200次，C→F为26次；W→C为303次，但C→W为320次，数学双向流动后净值略为负。
- 因而该阶段结果证明了跨分布平均作答与格式稳定性的迁移，没有证明净数学能力迁移。

## 4. 判分审计与局限

- GSM8K gold自判1319/1319通过，数值正负对照通过。
- 结果仅适用于Init/v2历史比较，不能替代C1当前结论。
- 公共GSM8K结果不是官方榜单；单训练种子和不等生成算力仍是限制。
- MATH-500的输入、历史生成、重判和审计不在正文展示，归档入口见下节。

## 5. 结论与证据索引

> 对Init/v2这一历史阶段，GSM8K的平均作答和格式稳定性提高，但净数学项与pass覆盖没有提高。
> C1是否改变这一判断，必须阅读[13](13-c1-multidimensional-report.md)，不能由本文外推。

GSM8K证据：

- `results/public-comparison-gsm8k-v2-vs-init.json`
- `results/public-gsm8k-v2-vs-init-transitions.json`
- `results/public-eval-manifest.json`

公共MATH-500@768归档入口（不在正式报告正文展示数值或分析）：

- `results/public-comparison-math500-v2-vs-init.json`
- `results/public-math500-v2-vs-init-transitions.json`
- `results/math500-grader60s-audit.json`
- `results/README.md`的“历史结果与弃用边界”
