# Qwen2.5-3B 单副本 PP3 + 关闭 offload 验证报告

日期：2026-12-15
实验根目录：`/home/shanhaizhibian/yw/learning/pp3-single-opt`

## 结论

- **功能链路已完成**：三节点组成一个 vLLM PP3/TP1 引擎，与 Megatron actor PP3/TP1 对齐；两步训练、逐步 adapter 热更新、关闭 param/optimizer offload、checkpoint 保存及从 step 2 恢复并训练到 step 4 均通过。
- **rollout 权重副本显著减少**：三副本为 `3 × 5.82 = 17.46 GiB`；单 PP3 的 PP0/PP1/PP2 分别为 `2.33/1.75/2.33 GiB`，合计 `6.41 GiB`，下降 **63.3%**。PP0 和 PP2 均包含词表相关权重，不能简单按完整模型的三分之一估算。
- **性能没有提升**：四步固定负载下，单 PP3 稳态 step 2–4 为 **41.71 s**，三副本 offload-off 为 **34.25 s**，慢 **21.8%**；固定回复生成吞吐下降 **19.7%**。因此它是副本/权重拓扑优化，不是速度优化。
- **等 KV 的系统内存未达标**：PP worker 存在约 8–10 GiB 的额外匿名驻留。等 8 GiB 和等 1 GiB KV/节点时，单 PP3 的三节点稳态内存中位数合计都高于三副本 offload-off；等 1 GiB KV 时高 **15.67 GiB（12.5%）**。不能把权重分片节省直接写成系统内存节省。
- 实验 launcher 默认使用独立、有界的 **1 GiB KV/PP rank**，实测全局容量 **87,376 tokens**，远高于 `max_num_seqs=3 × max_model_len=1024` 的 3072-token 需求；KV1 与 KV8 的第二步耗时分别为 41.859 s 和 41.893 s，基本不变。KV 收益与单副本收益分开报告。

## 代码改动

增量 diff：`results/pp3-single-code.diff`（163 行）。

1. `RolloutConfig`：仅允许已验证的 async vLLM、PP>1、DP1 路径；SGLang、TRT-LLM 和未验证 PP+DP 继续拒绝。
2. `vLLMHttpServer`：传递 `pipeline_parallel_size`；禁止 `engine_kwargs` 覆盖 verl 管理的 PP 参数；多节点启动前按 Ray node IP 设置 Gloo/NCCL 接口，无法选择且未显式配置时直接失败。
3. LoRA 热更新：空 adapter tensor 或 vLLM `add_lora` 返回失败时立即抛错，不再静默生成。
4. 实验脚本与源码均在隔离目录；默认 `param_offload=false`、`optimizer_offload=false`，KV 独立管理。

## 正确性与恢复验证

- CPU 回归：**86 passed**，日志为 `logs/test-pp3-regression-final-v2.log`。
- 初次两步：`q25-3b-pp3-single-offload-off-smoke-v3`，Ray job `raysubmit_ZDJwfi9UKnQFJGVU`，退出码 0。
- 加固后两步：`q25-3b-pp3-single-offload-off-final-v8`，Ray job `raysubmit_6KUG4U3gkSNr7F9k`，退出码 0。
- 独立 1 GiB KV 两步：`q25-3b-pp3-single-offload-off-kv1-v12`，退出码 0。
- 最终关闭 Ray 日志去重后，每次更新在三个 PP rank 均记录 `loaded_params: 504`；v8/v12 各得到 9 条记录（初始同步及两轮更新）。
- 初始 adapter→step 2：**504/504** 张量发生变化，最大绝对变化 `3.0517578125e-05`。
- 恢复 step 2→step 4：**504/504** 张量继续变化，最大绝对变化 `6.103515625e-05`；step 3/4 有有限梯度，并保存 model/optimizer/extra 分片、HF adapter 和 task-runner 侧 data.pt。
- 非共享文件系统上的 DCP 恢复需要一个独立快照：每个节点都要有 `.metadata` 和全部三个 rank 的 model/optimizer/extra 分片，task-runner 节点还需 `data.pt`。未向原始 smoke-v3 checkpoint 补写文件。
- 未使用 GSM8K/MATH-500 调参或选点，也未改动历史 C1/700 步结论。

## 四步固定负载 A/B

固定条件：相同数据顺序；`ignore_eos=true`；每步 3 条回复、每条 768 tokens；关闭动态补样；每节点 KV 8 GiB；不保存 checkpoint。三组逐步总 tokens 均为 `[2556, 2574, 2619, 2556]`（含不同 prompt 长度），跨组完全一致。

| 配置 | 平均 step (s) | 稳态 step 2–4 (s) | 平均 gen (s) | old-log-prob (s) | update actor (s) | 权重同步 (s) | 固定回复 gen tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 三副本 TP1，offload 开 | 37.382 | 34.650 | 32.741 | 1.602 | 2.412 | 0.606 | 70.37 |
| 三副本 TP1，offload 关 | 36.963 | 34.250 | 32.769 | 1.396 | 2.150 | 0.624 | 70.31 |
| 单副本 PP3，offload 关 | 45.109 | 41.711 | 40.817 | 1.368 | 2.145 | 0.758 | 56.45 |

解释：

- 仅关闭 offload，平均 step 快 **1.12%**，生成时间不变；old-log-prob 和 update actor 分别约快 13% 和 11%。
- 关闭 offload 后，运行内系统峰值相对起始低点在 node1/2/3 分别减少约 **3.65/3.53/2.46 GiB**。
- PP3 的 actor 更新时间与三副本 offload-off 基本一致，主要回归来自跨节点 pipeline generation 和权重同步。
- 这是四步单次实测，不作为统计显著性或模型精度结论。

## 实际内存与 1 GiB KV 对照

以下使用 `/proc/meminfo` 的 `MemTotal-MemAvailable`，窗口为首次权重同步完成到最后一次权重同步，排除模型加载与进程销毁。每行是各节点窗口中位数；合计是三个中位数之和，并非同一时刻的全局快照。

| 配置 | KV/节点 | node1 (GiB) | node2 (GiB) | node3 (GiB) | 三节点中位数合计 (GiB) |
|---|---:|---:|---:|---:|---:|
| 三副本 TP1，offload 关 | 8 GiB | 59.106 | 43.690 | 49.846 | 152.642 |
| 单 PP3，offload 关 | 8 GiB | 64.579 | 46.913 | 50.429 | 161.921 |
| 单 PP3，offload 关 | 1 GiB | 54.511 | 42.839 | 43.302 | 140.652 |
| 三副本 TP1，offload 关 | 1 GiB | 50.241 | 36.076 | 38.662 | 124.979 |

进程 PSS 对照（`results/pss-comparison-final.json`）：

- 普通 TP1 vLLM worker：约 `2.55/2.69/2.55 GiB`。
- PP worker，8 GiB KV：`10.90/12.59/11.07 GiB`。
- PP worker，1 GiB KV：`10.91/12.54/11.07 GiB`。
- KV 缩减不改变 worker PSS；额外 PP 驻留主要是私有匿名页，不是 KV，也不能仅凭 PSS 断言它是完整 CPU 权重副本。

**等 1 GiB KV 的最终判定**：单 PP3 的三节点中位数合计为 `140.653 GiB`，三副本为 `124.979 GiB`；PP3 高 `15.674 GiB`（约 **12.5%**），node1/2/3 分别高 `4.270/6.764/4.640 GiB`。因此本轮主验收中的“单副本降低实际系统内存”**未通过**。1 GiB KV 对两种拓扑都能独立降低内存，但不改变 PP3 的相对回归；当前不应以节省系统内存为目的替换原三副本路径。后续先定位 PP worker 的额外匿名驻留，共享冻结基座仍不纳入本轮。

## 产物与复现

- 默认优化 launcher：`scripts/run_q25_3b_pp3_single.sh`。
- 四步 A/B：`scripts/run_fixed_ab.sh`；独立校验器：`scripts/validate_fixed_ab.py`。
- 汇总：`results/fixed-ab-summary.json`、`results/fixed-ab-derived.json`、`results/fixed-ab-steady-system.json`。
- 最终两步：`results/final-v8-summary.json`、`results/final-kv1-v12-summary.json`。
- 失败及修复记录：`results/attempts.json`。
- 最终文件哈希：`state/final-sha256.json`；三节点源码一致性：`logs/final-source-hashes-by-node.log`。
- 原始 verl 基线文件最终 SHA256 均未改变：`state/original-source-integrity-final.json`。原源码、RSI-agent 文档、历史 checkpoint 和评测产物未修改。
- 实验源码与脚本保持本地未提交、未推送；本报告单独提交到 RSI-agent。原始回答、模型权重和大日志未放入 Git。
