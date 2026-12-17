# 3B/27B veRL 单基座共享 A/B 归档

日期：2026-12-17。硬件：3×DGX Spark（GB10 统一内存）；拓扑：Megatron PP3/TP1/DP1 + 单个 vLLM PP3/TP1/DP1 rollout 副本；冻结未合并 LoRA；BF16 dense，不含 FP8/MoE 或 35B/200B 结论。

本目录归档本轮同权重 BF16 性能/整机内存/精度 A/B 的文档、机器可读汇总、launcher、诊断与源码差异 patch。完整源码快照、原始证据和可复现手册同时归档在 `weiying23/multi-dgx-setup` 的 `04-verl训推单副本-优化代码文档/`。

## 关键结论

| 模型 | 臂 | 同刻三节点峰值 | 基线增量 | vLLM 加载 | 变化 |
|---|---|---:|---:|---:|---:|
| 3B | native | 69.89 GiB | 48.08 GiB | 6.41 GiB | — |
| 3B | shared | 64.24 GiB | 42.14 GiB | 0.06 GiB | 峰值 -5.64 GiB (-8.1%)；增量 -5.94 GiB (-12.4%) |
| 27B | native | 177.84 GiB | 155.60 GiB | 57.97 GiB | — |
| 27B | shared | 118.64 GiB | 95.94 GiB | 0.51 GiB | 峰值 -59.21 GiB (-33.3%)；增量 -59.66 GiB (-38.3%) |

- 两臂使用同一份 BF16 权重，仅切换 `SHARE_MEGATRON_BASE`；共享臂三 rank 均 `copied_base_bytes=0`、`MEGATRON_BASE_AUDIT_OK`。
- **3B 精度**：`full_determinism=true`（`VLLM_BATCH_INVARIANT=1`）严格组两臂 3/3 条 768-token 输出逐字一致、output SHA 相同、所有精度指标逐位相同；可判定零退化。
- **27B 精度**：同 BF16 目录、temp=1/top_k=1/raw_logprobs 对齐运行中两臂 3/3 输出逐字一致、actor 重算指标逐位相同；vLLM `rollout_log_ppl` 差约 `1.1e-3`，同臂复跑本身会出现近等概率 token 分叉；`FULL_DETERMINISM=true` 因 vLLM 不支持 `GDN_ATTN` batch-invariant 失败。结论为“未观察到精度退化”，不能宣称逐 token 位级一致。
- 27B 正式 perfmem 是 `TEMPERATURE=0`、reward 全 0、`grad_norm=0` 的固定零梯度负载，不用于 actor-vs-rollout 精度门槛；精度结论来自独立 precision-only 运行。
- 3B 降幅受单副本上限约束：独立加载合计仅 6.41 GiB，最多可省约 6.35 GiB，实测降幅已接近上限；不是性能加速结论。

## 文档与数据索引

| 内容 | 路径 |
|---|---|
| 正式性能/整机内存 A/B（含算法限制、算力/精度、273 GB/s 带宽分析） | [results/PERF_MEMORY_3B_27B.md](results/PERF_MEMORY_3B_27B.md) |
| 3B/27B 精度 A/B 完整记录 | [results/PRECISION_PARITY_3B_27B.md](results/PRECISION_PARITY_3B_27B.md) |
| 3B/27B 实验流程 13 条踩坑 | [results/PITFALLS_3B_27B.md](results/PITFALLS_3B_27B.md) |
| 三机适配与新模型接入踩坑手册 | [results/VERL_DGX3_ADAPTATION_PLAYBOOK.md](results/VERL_DGX3_ADAPTATION_PLAYBOOK.md) |
| 27B 单基座 IPC 端到端验收 | [results/q38-27b-bf16-ipc-single-base-validation.md](results/q38-27b-bf16-ipc-single-base-validation.md) |
| 3B IPC 验证与历史张量审计 | [results/META_IPC_VALIDATION.md](results/META_IPC_VALIDATION.md) |
| NCCL/KV/内存清理 | [results/MEMORY_REDUCTION_NCCL_KV.md](results/MEMORY_REDUCTION_NCCL_KV.md) |
| 通用 BF16 IPC 测试（142 passed） | [results/generic-bf16-ipc-tests.md](results/generic-bf16-ipc-tests.md) |
| 失败/排除/口径受限 run 索引 | [results/attempts.json](results/attempts.json) |
| 机器可读汇总 | `results/*.summary.json`、`results/*.json`、`results/*.exit-code` |
| 3B/27B launcher | `scripts/run_q25_3b_pp3_single.sh`、`scripts/run_q38_27b_bf16_ipc.sh` |
| 反量化/汇总/内存探针 | `diagnostics/` |
| 通用 BF16 IPC 源码差异 | `patches/verl-generic-bf16-ipc-3b-27b.diff` / `.stat` |

完整源码与 `04-verl三机适配与新模型接入踩坑.md` 见 `multi-dgx-setup/04-verl训推单副本-优化代码文档/`。原始日志、模型权重和 rollout 响应不进入 Git；`results/` 保留汇总与失败退出码。
