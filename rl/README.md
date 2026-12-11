# rl/ · GRPO 数学能力归因实验线（3×DGX Spark, 2026-12-04 ~ 12-10）

> 一句话：**GRPO 提升的是数学还是格式？——先用四层归因把问题拆开，
> 再用文献配方把数学学习真正打开。**

## 背景与位置

主仓（RSI 双通道回路）用单机闭环研究"权重×harness"协同进化；
本目录是姊妹实验线：在 **3×NVIDIA GB10（DGX Spark）+ ms-swift
PP3 三机**上，对 Qwen2.5-3B-Instruct（配 Qwen3.8-27B-FP8 参照臂）做
GRPO 训练，研究 RLVR 收益的**归属**。评测纪律完全继承主仓
（纪律 §4/§8）：probe/promo 做选择，held-out 450 题 avg@3 出结论，
单一判分实现，训练池与 held-out 零重叠。

## 故事线（十三篇，按时间顺序）

| 篇 | 内容 | 一句话结论 |
|---|---|---|
| [01](docs/01-truncation-accident-and-question.md) | 截断事故与问题诞生 | GRPO +10.52pp，但 81% 是格式；76% 的格式失败"其实算对了" |
| [02](docs/02-attribution-method.md) | 四层归因方法 | C/T/F/W 分解 + 反事实基线 + pass@k + 逐题审计 |
| [03](docs/03-grpo-v1-format-only.md) | 3B v1：768 训练 | 数学 −0.74pp、低于反事实 79.41%；相对384训练pass@3不增——**格式假提升** |
| [04](docs/04-27b-saturation.md) | 27B 参照臂 | 98.59→98.89 不显著（p=1.0）——饱和；3B 差距是容量不是题库 |
| [05](docs/05-literature-recipe-v2.md) | v2 文献配方 | DAPO+全池+多分量奖励+500 步：**数学 +0.81pp 转正**，pass@3 破顶 93.11% |
| [06](docs/06-per-problem-audit.md) | 逐题审计 | 6 道严格数学改进全部手工验算通过——修复模式聚类为程序升级 |
| [07](docs/07-pool-generalization.md) | 全池泛化检验 | 1410题复测delta +13.03pp；26道严格数学题100%验算通过；按恢复ID分层后，v2/C1在未接受题上仍有增益 |
| [08](docs/08-ablation-B-and-D.md) | B/D组消融 | 动态采样是必要条件：净效应+3.63pp且98%来自数学；步数收益在400步后进入平台期 |
| [09](docs/09-c2-training-complete.md) | C2训练阶段记录 | 无0.2部分分的C2完成500步并选择400；1410 avg@3 80.24%，低于v2，无held-out结论 |
| [10](docs/10-c1-binary-reward.md) | C组奖励消融 | **纯二元C1达85.33%，显著高于v2的81.33%；+4.00pp全部来自数学错误减少，多分量奖励不必要** |
| [11](docs/11-ablation-archive.md) | 消融总档案 | B/D/C完成状态、配对JSON、配置、负面结果、残余失败与未归因项集中归档 |
| [12](docs/12-public-external-validation.md) | 公共集外部验证 | GSM8K +3.99pp、MATH-500 +2.73pp，但两者增益均由格式主导；GSM8K pass@3略降 |
| [13](docs/13-c1-multidimensional-report.md) | C1多维综合评估 | 同400步仍显著优于v2；公共W数学转正并扩大覆盖，但回答变长、MATH截断吞噬部分收益 |

## 文档归类与阅读入口

编号表示实验发生的时间顺序；按研究用途，当前文档分为五类：

| 类别 | 文档 | 主要回答的问题 |
|---|---|---|
| **问题与方法** | [01](docs/01-truncation-accident-and-question.md)、[02](docs/02-attribution-method.md) | 为什么总分提升可能是假象；如何用C/T/F/W、反事实和pass@k拆解收益 |
| **基线与参照** | [03](docs/03-grpo-v1-format-only.md)、[04](docs/04-27b-saturation.md) | 旧3B配方是否只修格式；27B参照为何接近饱和 |
| **主配方、审计与泛化** | [05](docs/05-literature-recipe-v2.md)、[06](docs/06-per-problem-audit.md)、[07](docs/07-pool-generalization.md) | v2为何出现数学收益；逐题改进是否真实；能否泛化到1410题 |
| **消融、奖励与负面结果** | [08](docs/08-ablation-B-and-D.md)、[09](docs/09-c2-training-complete.md)、[10](docs/10-c1-binary-reward.md)、[11](docs/11-ablation-archive.md) | DS、步数和奖励分别有什么作用；C2回退及尚未完成的控制是什么 |
| **公共验证与综合判断** | [12](docs/12-public-external-validation.md)、[13](docs/13-c1-multidimensional-report.md) | 提升是否迁移到GSM8K/MATH-500；数学、格式、覆盖和成本如何权衡 |

推荐阅读路径：

- **只看结论**：本README → [13综合报告](docs/13-c1-multidimensional-report.md) → [11消融档案](docs/11-ablation-archive.md)。
- **理解归因方法**：01 → 02 → 06 → 07。
- **复现实验**：11中的配置/证据索引 → `experiments/` → `scripts/` → `results/`。
- **跟踪当前RSI-R1**：13的§8 → `results/ablation-status-and-results.json`的`rsi_r1` →
  `experiments/q25-grpo-rsi-r1-C1-pool1410-ds500.conf`。R1仍在训练，尚无新一轮能力结论。

## 总结果表（450 题 held-out avg@3，协议全程一致）

| 臂 | avg@3 | pass@3 | parse_fail | 数学净贡献(vs init) |
|---|---:|---:|---:|---:|
| init（共享一步 SFT） | 69.63% | 89.56% | 12.89% | — |
| v1（旧配方 GRPO） | 78.00% | 92.00% | 2.44% | **−0.74pp** |
| B1（关闭动态采样） | 77.70% | 89.56% | 0.74% | **−1.93pp** |
| **v2（文献配方 GRPO）** | **81.33%** | **93.11%** | 0.44% | **+0.81pp** |
| **C1（DS + 纯二元奖励，最佳内部臂）** | **85.33%** | **96.44%** | 0.96% | **+4.67pp** |
| 27B 参照 | 98.59% | 99.33% | 1.33% | — |

关键显著性：v2−init +11.70pp [8.89, 14.59] p=4.9e-10；
v2−v1 配方效应 +3.33pp [0.89, 5.78] p=0.017（其中一半来自数学）；
**C1−v2 +4.00pp [1.48, 6.52] p=0.0021，净数学贡献+4.22pp**。

## 公共外部验证（init / v2 / C1，非官方榜单协议）

| 数据集 | init avg/pass@3 | v2 avg/pass@3 | C1 avg/pass@3 | C1−v2 avg | C1−v2 W |
|---|---:|---:|---:|---:|---:|
| MATH-500 | 46.20 / 61.60% | 48.93 / 63.00% | **50.87 / 65.40%** | +1.93pp（不显著） | **+4.40pp** |
| GSM8K（默认后端） | 73.16 / 89.54% | 77.15 / 88.78% | **80.44 / 91.28%** | **+3.29pp [+1.87,+4.65]** | **+3.11pp** |

MATH-500生成预算补充对照（同样三轮、无工具，非官方榜单）：

| 模型 | 768 avg/pass@3 | 1536 avg/pass@3 | 1536−768 avg |
|---|---:|---:|---:|
| Init | 46.20 / 61.60% | **50.13 / 69.40%** | **+3.93pp [+1.60,+6.20]** |
| C1 | 50.87 / 65.40% | **57.53 / 72.00%** | **+6.67pp [+3.93,+9.33]** |

相同1536预算下，C1−Init avg为**+7.40pp [+4.87,+9.93]**，rep0 McNemar p=0.000125；
pass仅+2.60pp且不显著（p=0.1711）。C1的completion token总量比Init多28.12%，
所以同预算数学avg提升成立，但仍伴随回答变长的成本。原始回答不进入git，配对统计见
`results/public-comparison-math500-init-C1-len1536.{json,md}`。

v2单独的公共增益由格式主导；C1则在两个公共集都出现正W数学贡献。
MATH-500中T截断−2.33pp抵消了大部分数学收益；C1的1536-token补充诊断为57.53/72.00%，
较768提高6.67/6.60pp，实际completion token总量增加15.03%，但无v2同预算对照，不替换主结果。
GSM8K默认后端avg与pass均显著高于v2
（pass +2.50pp，p=0.00246）。FlashInfer独立重复为79.98/90.90%，默认−FI仅+0.45pp
[−0.83,+1.74]，无单向抬分迹象；但三轮逐字回答相同率为0，正式比较不混用后端。
C1回答更长、成本更高，不能称所有维度全面占优。
详见[12](docs/12-public-external-validation.md)和[13](docs/13-c1-multidimensional-report.md)。

## 核心结论

1. **格式假提升是真实现象**：旧配方 GRPO 的全部净收益可由格式合规
   解释（甚至跑不赢"只修格式"的反事实基线 79.41%）。RLVR 报告
   净提升前必须做格式/数学分解。
2. **配方责任大于容量责任（3B 上）**：换用文献配方后数学学习真实
   发生；C1进一步证明纯二元奖励足够且更强，多分量奖励不是必要条件。
3. **但 RL 有天花板**：C1的pass@3=96.44%，与27B参照的99.33%
   仍有差距；27B模型与协议不完全同质，该差距只作参照，不作纯容量因果分解。
4. **归因方法本身是本线最大产出**：四层方法栈（转移分解/反事实/
   pass@k/逐题审计）可移植到任何 RLVR 归因场景。

## 目录

```
docs/         时间线文档（方法+数据+结论）
scripts/      全部可运行脚本：
  q38_eval.py               评测 harness（与 lockbox/ 同源；held-out 唯一读方）
  q38-rsi-reward-v1.py      二元奖励插件（v1）
  q38-rsi-reward-v2.py      多分量奖励插件（v2：1.0/0.2/0.05/0）
  q38-rsi-reward-c2.py      C2奖励插件（1.0/0.05/0）
  compare_evals.py          固定SFT/GRPO目录的配对统计
  compare_paired_evals.py   任意同协议双臂的配对统计 + pass@k双向变化
  prepare_public_eval.py    公共题集转换与SHA256 manifest
  run_public_eval.sh        GSM8K/MATH-500 init/v2/C1可恢复评测
  run_pool1410_arm.sh       锁定输入哈希和生成参数的1410复测
  analyze_transitions.py    C/T/F/W 错误转移分解
  analyze_rsi_signal.py     同一G=3重rollout的二元/多分量信号审计
  recover_accepted_training_sets.py 从post-DS completions精确恢复原题ID/顺序
  analyze_training_exposure.py 按评测checkpoint的实际接受题流分层1410结果
  analyze_passk.py          pass@k 采样天花板
  audit_math_improvement.py 逐题审计（LaTeX-aware gold 检测）
experiments/  共享init、v1/v2、27B参照及B/C组消融配置，
              ms-swift launcher 格式（另见 multi-dgx-setup 仓库）
results/      机器可读指标、配对比较、成本、哈希和运行状态（JSON/MD）；
              原始模型回答保留在git之外的eval/eval-import目录
  recovered-training-logs/  v1/v2/C1/C2原始训练日志副本、逐步题目ID和replay审计数据
```

## 复现要点

- 环境：ms-swift（Megatron 后端）+ vLLM rollout 分离，三机 PP3。
  node1的FA故障已定位为容器缺少`cuda/compat/lib -> lib.real`软链接；补齐后
  默认FlashAttention冒烟通过，三机均可使用默认后端。历史FlashInfer结果仅作独立重复验证。
  工程坑全表见 `multi-dgx-setup` 仓库 `03-ms-swift三机训练.md`（40 条）。
- 数据：frozen_academic_v1 固定题库 1500（一源五角色：probe/promo/
  train-pool/held-out 各司其职，SHA 校验零重叠）；v2 训练池 1410 =
  1500 − probe 50 − promo 40。
- 判分：`rsi/grade.py` 唯一算法（继承纪律 §2）。
- 已知遗留（v3 候选变量）：LoRA rank 8→64（与文献最大差距）、G3→G8、
  500个接受训练组小于1410池。2026-12-10已从node3的post-DS `completions.jsonl`
  精确恢复接受题流：完整500步的v2/C1/C2分别覆盖388/385/389道唯一题；
  `results/recovered-training-logs/`保存原始日志、逐步ID和原序replay数据。
  按实际评测checkpoint的1410曝光分层见`results/pool1410-training-exposure.{json,md}`。
