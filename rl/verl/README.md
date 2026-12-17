# verl训练环境与接入层

本目录保存本项目的verl配置、数据/奖励适配、实验脚本、测试、上游兼容补丁，以及2026-12-17的3B/27B单基座共享A/B报告与汇总数据。上游源码位于独立的`/home/shanhaizhibian/yw/learning/verl`，ms-swift历史路径保持不变。

## 2026-12-17 更新：3B/27B 同权重 BF16 单基座共享 A/B

- 本轮实验在独立目录 `pp3-single-opt/` 完成，归档入口：[pp3-single-opt/README.md](pp3-single-opt/README.md)。
- 关键结果：3B 同刻三节点峰值 69.89 → 64.24 GiB（-5.64 GiB / -8.1%），`full_determinism=true` 严格组两臂输出与精度指标逐位一致；27B 峰值 177.84 → 118.64 GiB（-59.21 GiB / -33.3%），对齐样本 actor 指标逐位一致，vLLM `rollout_log_ppl` 差约 `1.1e-3`，未观察到精度退化但不能宣称逐 token 位级一致。共享臂三 rank 均 `copied_base_bytes=0`、`MEGATRON_BASE_AUDIT_OK`。
- 文档与数据：`pp3-single-opt/results/` 含性能/内存报告、精度对照、13 条踩坑、三机适配与新模型接入手册、27B 单基座验收、142 项 CPU 测试记录、全部 summary JSON 与失败退出码；`scripts/` 和 `diagnostics/` 含 3B/27B launcher、反量化与汇总探针；`patches/verl-generic-bf16-ipc-3b-27b.diff` 为通用 BF16 IPC 源码差异。
- 完整源码快照与可复用接入手册归档于 `multi-dgx-setup/04-verl训推单副本-优化代码文档/`。
- 边界：27B 因 vLLM 不支持 `GDN_ATTN` batch-invariant 无法启用 `FULL_DETERMINISM`；共享路径拒绝 FULL CUDA Graph；3B shared resume 仍 fail-closed，27B 已由 `resume8` 验证新进程 IPC rebind；35B/MoE/FP8 与 200B 未验证。
- 本目录此前未跟踪的 `patches/`、`scripts/`、`rewards/`、`tests/`、`docker/`、`experiments/` 已随本轮一并纳入版本管理；下文“当前状态”保留 2026-12-12 的原始接入记录用于追溯。

## 当前状态（2026-12-12 基线记录）

- verl源码：`/home/shanhaizhibian/yw/learning/verl`
- 固定commits：verl `bb7ae42ac4a935d43973ac60b1470db97e08dc49`；Megatron-LM `fa4e739c04bc6b628d716d1d5dc980b65e94bf5e`；Megatron-Bridge `c9451327102e19cffb8f7702425160e37e78c9d5`
- 隔离环境：`/home/shanhaizhibian/yw/learning/verl/.venv-gb10`
- 当前目标：现有Qwen3.8-27B-FP8、三机PP3、C1参数的verl/ms-swift同步GRPO对照及公共集一致性测试；70B+仅保留为后续路线。
- Filter公共评测已完成，node2独立27B原生FP8＋SFT LoRA＋sleep/wake smoke已通过；三机PP3两步smoke正在执行。
- 已通过：核心导入、MegatronEngine/AutoBridge导入、Megatron＋vLLM＋GRPO Hydra组合、三机Ray、verl官方78项CPU协议测试、项目2项适配测试。
- 27B C1 PP3启动脚本已完成真实Hydra渲染及14项配置断言；首轮采用BF16 LoRA训练＋原生FP8 rollout。Ray NodeID master解析、按节点Ray IP选择Gloo/NCCL网卡两个兼容补丁已归档；三节点WorkerGroup master断言及Gloo all-reduce均已通过。

## GB10环境边界

现有NGC镜像提供CUDA、torch、vLLM、Megatron和PEFT。venv使用`--system-site-packages`复用这些GPU包；verl/Core/Bridge通过venv内`.pth`注册固定源码，缺失依赖由uv单独安装，避免editable构建的容器git所有权问题以及`uv`降级或替换GPU栈。GPU相关的TransferQueue/tensordict/torchdata使用`--no-deps`，venv内不得出现第二套torch/CUDA wheel。

实跑基线包含`transformers 5.22.2`，高于当前verl `setup.py`声明的`<5.19`；torch/vLLM也与官方锁定版本不同。Bridge期望的Core子模块commit为`d6679f...`，当前使用独立Core `fa4e739...`并通过导入验证，仍属于**待GPU smoke test验证的自定义组合**。不得直接执行全量`uv sync --extra megatron --extra vllm`覆盖现有环境。recipe子模块不是核心运行依赖，当前因网络超时保持未初始化。

在现有`q38-mg`容器中复现环境：

```bash
bash /workspace/learning/RSI-agent/rl/verl/scripts/bootstrap_gb10_venv.sh
```

环境激活：

```bash
cd /workspace/learning/verl
source .venv-gb10/bin/activate
```

## 目录职责

- `configs/`：Hydra/YAML配置；
- `experiments/`：冻结实验配置和版本manifest；
- `scripts/`：环境、数据、启动、归档和profile工具；
- `rewards/`：复用`rsi.grade.grade_one`的verl薄封装；
- `engine/`、`rollout/`：项目级扩展glue；深度后端修改进入独立verl/Megatron fork；
- `docker/`：目标集群环境定义；
- `tests/`：不依赖GPU的适配层测试；
- `pp3-single-opt/`：2026-12-17 的 3B/27B 同权重 BF16 单基座共享 A/B 报告、汇总数据、launcher、诊断与源码差异 patch。

共享数据、held-out和`lockbox/q38_eval.py`保持后端中立。verl派生Parquet写入`rsi-q38/verl/datasets/`，训练产物写入`output/verl/`，日志写入`logs/verl/`，不与ms-swift结果混用。

三机控制与网络前置检查：

```bash
bash rl/verl/scripts/ray_cluster.sh start
bash rl/verl/scripts/ray_cluster.sh smoke
# 在node1已激活venv的容器内运行；覆盖三节点master、接口选择和CPU Gloo all-reduce。
RAY_AUTH_MODE=disabled RAY_ADDRESS=192.168.0.1:6379 \
  python rl/verl/scripts/ray_worker_group_smoke.py
```

上游兼容补丁为`patches/ray-master-node-id.patch`和`patches/ray-socket-ifname.patch`；版本及验证证据见`experiments/environment-gb10-bb7ae42.json`。
