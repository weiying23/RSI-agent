# 3B/27B veRL 单基座共享 A/B 归档

日期：2026-12-17。硬件：3×DGX Spark（GB10 统一内存）；拓扑：Megatron PP3/TP1/DP1 + 单个 vLLM PP3/TP1/DP1 rollout 副本；冻结未合并 LoRA；BF16 dense，不含 FP8/MoE 或 35B/200B 结论。

本目录归档本轮同权重 BF16 性能/整机内存/精度 A/B 的文档、机器可读汇总、launcher、诊断与源码差异 patch。完整源码快照、原始证据和可复现手册同时归档在 `weiying23/multi-dgx-setup` 的 `04-verl训推单副本-优化代码文档/`。

## 关键结论（每臂 5 次 run 级中位数，内存口径为 8 秒对齐峰值）

| 模型 | 臂 | n | 8 秒对齐峰值中位数 GiB [95% CI] | 基线增量中位数 GiB [95% CI] | vLLM 加载合计中位数 GiB | 变化 |
|---|---|---:|---:|---:|---:|---:|
| 3B | native 正式（FULL_AND_PIECEWISE） | 5 | 70.66 [69.73, 71.60] | 48.30 [47.86, 48.64] | 6.41 | — |
| 3B | native + PIECEWISE（graph 对照） | 5 | 70.52 [70.16, 71.33] | 48.19 [48.14, 48.49] | 6.41 | 相对 native -0.13 GiB（CI 跨 0）；gen 慢约 2.0 s |
| 3B | native aligned（graph/layout/init/allocator 对齐） | 5 | 71.23 [70.77, 71.81] | 48.68 [48.26, 48.87] | 6.41 | 相对 shared +6.83 GiB（CI [6.23, 7.70]） |
| 3B | shared 正式（PIECEWISE） | 5 | 64.41 [63.57, 64.73] | 41.78 [41.55, 42.60] | 0.06 | 峰值 **-6.25 GiB (-8.8%)**；增量 -6.51 GiB (-13.5%) |
| 27B | native 正式（fused GDN） | 5 | 177.43 [176.25, 178.26] | 155.60 [153.52, 156.21] | 57.97 | — |
| 27B | native GDN triton（triton+projection_contiguous） | 5 | 177.28 [176.37, 177.69] | 154.72 [154.25, 155.20] | 57.97 | 相对 native -0.15 GiB（CI 跨 0） |
| 27B | shared 正式（triton 常规 GDN + add_fp32 norm） | 5 | 118.70 [118.13, 119.14] | 96.20 [95.49, 96.67] | 0.51 | 峰值 **-58.72 GiB (-33.1%)**；增量 -59.40 GiB (-38.2%) |

- **配置口径**：不是“仅切换 `SHARE_MEGATRON_BASE`”；shared 路径还要求 `load_format=megatron_ipc`、QKV `projection_contiguous`，3B 还伴随 graph/init/allocator 差异，27B 还伴随 GDN fused→常规 triton 与 `linear_attn.norm.weight` 的 `add_fp32` 延迟变换。完整差异表和对照臂见报告第 1.2 节。
- **审计**：全部 35 个正式/对照 run exit 0；shared 三 rank 真实计算的 `copied_base_bytes=0`、`MEGATRON_BASE_AUDIT_OK` 通过（每轮 30 条 OK、0 FAIL）；训练 parity 的 shared 内容/版本哈希各 rank 稳定。
- **3B 归因**：独立 vLLM 加载上限约 6.35 GiB，实测加载下降 6.35 GiB；graph 单独变化对峰值影响很小（-0.13 GiB，CI 跨 0），对齐对照 native aligned vs shared 为 +6.83 GiB；正式 native vs shared 仍不能写成“仅 IPC 共享”。
- **27B 归因**：加载下降 57.46 GiB；5 次中位数峰值下降 58.72 GiB，残余约 1.26 GiB（此前 4 次均值约 1.75 GiB）；GDN+layout 对照相对 native -0.15 GiB（CI 跨 0），相对 shared 仍差 58.57 GiB（扣除加载差后残余约 1.11 GiB，包含共享绑定/norm 延迟变换/运行时/测量）；残余不归因于共享基座。
- **3B 精度**：严格组两臂 3/3 条 768-token 输出逐字一致、精度指标逐位相同；但为单 prompt/单步/零梯度、`top_k=1` 重复样本，只能表述为“在单 prompt、单步、零梯度配置下，推理/actor 前向未观察到数值差异”；默认组尚无同臂复跑直接证据，只与 27B 同臂非确定性一致。
- **27B 精度**：对齐样本 actor 指标逐位相同，vLLM `rollout_log_ppl` 差约 `1.1e-3`，包含 GDN/norm 实现路径差异；同臂复跑证明存在非确定性但不能单独排除路径差异；`FULL_DETERMINISM=true` 因不支持 `GDN_ATTN` batch-invariant 失败。结论为“未观察到精度退化”，不宣称逐 token 位级一致。
- **训练 parity/扩展样本**：3B/27B 固定响应单 prompt 3 步与 4 prompt×4 步（每题 1 正确+2 错误、scores `[1,0,0]`、非零 advantage/梯度）中，对齐 layout 的 native-contig 与 shared 的 gradient/adapter/optimizer hash 与数值 delta 逐位一致；4 prompt 运行 244 个精度/训练指标字段逐位相同（仅 52 个计时/CPU 内存/吞吐字段不同）。正式 native 的 gqa 与 shared 的 contiguous 存在 Megatron actor QKV layout 路径差异。
- **27B 正式 perfmem** 是 `TEMPERATURE=0`、reward 全 0、`grad_norm=0` 的固定零梯度负载，不用于 actor-vs-rollout 精度门槛；精度结论来自独立 precision-only/训练 parity 运行。

## 文档与数据索引

| 内容 | 路径 |
|---|---|
| 正式性能/整机内存 A/B（完整配置差异表、4 点质疑核对、算法限制、算力/精度、273 GB/s 带宽分析） | [results/PERF_MEMORY_3B_27B.md](results/PERF_MEMORY_3B_27B.md) |
| 5 次 run 级统计/自动生成表 | [results/REVISION_5RUN_STATS.json](results/REVISION_5RUN_STATS.json)、[results/REVISION_TABLES.md](results/REVISION_TABLES.md) |
| 原始 MemTotal/MemAvailable 时间序列（gzip）与索引 | `results/memory_series/*.memory-detail.jsonl.gz`、[results/memory_series/index.json](results/memory_series/index.json) |
| 3B/27B 精度 A/B、训练 parity 与多 prompt 非零 advantage 样本 | [results/PRECISION_PARITY_3B_27B.md](results/PRECISION_PARITY_3B_27B.md)、[results/TRAIN_PARITY_3B_27B.summary.json](results/TRAIN_PARITY_3B_27B.summary.json)、`results/train_parity/` |
| 3B/27B 实验流程 23 条踩坑 | [results/PITFALLS_3B_27B.md](results/PITFALLS_3B_27B.md) |
| 三机适配与新模型接入踩坑手册 | [results/VERL_DGX3_ADAPTATION_PLAYBOOK.md](results/VERL_DGX3_ADAPTATION_PLAYBOOK.md) |
| 27B 单基座 IPC 端到端验收 | [results/q38-27b-bf16-ipc-single-base-validation.md](results/q38-27b-bf16-ipc-single-base-validation.md) |
| 3B IPC 验证与历史张量审计 | [results/META_IPC_VALIDATION.md](results/META_IPC_VALIDATION.md) |
| NCCL/KV/内存清理 | [results/MEMORY_REDUCTION_NCCL_KV.md](results/MEMORY_REDUCTION_NCCL_KV.md) |
| 通用 BF16 IPC 测试（142 passed） | [results/generic-bf16-ipc-tests.md](results/generic-bf16-ipc-tests.md) |
| 失败/排除/口径受限 run 索引（31 条） | [results/attempts.json](results/attempts.json) |
| 机器可读汇总 | `results/*.summary.json`、`results/*.json`、`results/*.exit-code` |
| 3B/27B launcher | `scripts/run_q25_3b_pp3_single.sh`、`scripts/run_q38_27b_bf16_ipc.sh` |
| 反量化/汇总/内存探针 | `diagnostics/` |
| 通用 BF16 IPC 源码差异 | `patches/verl-generic-bf16-ipc-3b-27b.diff` / `.stat` |

完整源码与 `04-verl三机适配与新模型接入踩坑.md` 见 `multi-dgx-setup/04-verl训推单副本-优化代码文档/`。原始日志、模型权重和 rollout 响应不进入 Git；`results/` 保留汇总、原始内存时间序列压缩归档与失败退出码。
