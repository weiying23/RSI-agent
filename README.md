# test-RSI：单机双通道自进化回路（RSI demo）

> 纲领见 [PROGRAM.md](PROGRAM.md)，完整设计与研究结论见 [HANDOFF.md](HANDOFF.md)。
> 本 README 只讲：它是什么、纪律是什么、文档与代码在哪里、怎么跑。

## 这是什么

在一台 MacBook（M4 / 16GB）上闭合「权重 × harness」双通道自进化回路：

```
每代（arm_WH）：
  Phase A  harness 搜索（冻结 W_n）── probe 上比 3 个候选（2 程序化扰动 + W_n 自改指令）
  Phase B  数据生成 + 训练（冻结 H_{n+1}）── verified 解 → LoRA → W_{n+1}（fresh from base）
  Phase C  四变体 held-out 评估（lockbox 独立进程）
  Phase D  晋升门 + 归因入档（promo-val，held-out 绝不做选择）
```

三臂对照：`arm_W`（只训权重）｜`arm_H`（只进化 harness＝市面产品缩影）｜`arm_WH`（交替）。

- 定位：Self-HPO（arXiv:2610.22791）Table 1 的 M4/SFT 最小复现 + 四变体归因 + 坍缩消融
- 主张（claim-indexed）：**C1+C2**；C4 以 swap test 消融呈现；不主张 C5

## 评测纪律（不可违反，全文引用为「纪律§n」）

1. **改进者无手**：improver = (W, H) 纯文本进出，无工具、无文件访问
2. **单一判分实现**：`rsi/grade.py` 是唯一算法，`lockbox/*` 只读包装 + SHA256 校验
3. **held-out 三不**：不训练、不做选择、不被循环代码读取——唯一读方是 `lockbox/` 脚本
4. **选择与结论分离**：一切选择在烧毁型数据（probe/pool/promo-val）上做，结论只在 held-out 上出
5. **全轨迹归档**：hack 日志是一等产出，不是 bug 报告
6. **归因优先于提升**：每代四变体归因可解释
7. **回归保护默认开**（晋升门）；「接受回归」仅作消融
8. **统计功效先行**：held-out ≥400 题 + avg@3，否则不启动 P2

数据纪律：一源五角色一账本——`env_gen` 唯一数据源；实例 ID 全局唯一；
`state/ledger/` 记录每个 ID 的角色，永不跨角色复用。

## 文档结构

| 入口 | 内容与阅读用途 |
|---|---|
| [PROGRAM.md](PROGRAM.md) | 项目纲领、研究问题、RSI 判据、三臂协议和预注册验收标准 |
| [HANDOFF.md](HANDOFF.md) | 完整设计、实现背景、研究结论与历史交接上下文 |
| `v1.md`–`v4.md`、`v6_sft_balanced.md`–`v20_v18_continue.md` | 根目录现有版本实验记录；编号代表演进顺序，旧结论不自动覆盖新结论 |
| [调研文档/README.md](调研文档/README.md) | 论文 PDF、精读笔记、全文文本、文献全景和后续实践方案 |
| [rl/README.md](rl/README.md) | GRPO 数学能力归因的当前结论、证据边界和报告索引 |
| [rl/docs/](rl/docs/) | GRPO/RSI 分阶段报告；当前结论、历史记录和 PP3 优化记录在此分层 |
| [rl/results/README.md](rl/results/README.md) | 机器可读统计、比较结果、成本和 manifest 的证据索引 |
| [rl/verl/README.md](rl/verl/README.md) | veRL 训练环境、GB10 边界、接入层和三机复现说明 |
| [rl/verl/pp3-single-opt/README.md](rl/verl/pp3-single-opt/README.md) | 2026-12-17 的 3B/27B 同权重 BF16 单基座共享 A/B：性能/整机内存、精度、踩坑、三机接入手册、汇总数据与脚本 |

建议阅读路径：先读本 README 和 PROGRAM 理解协议，再从 rl/README 查看当前有效结论；需要追溯实验过程时读版本记录与 rl/docs，需要复核数字时进入 rl/results；3B/27B veRL 单基座共享 A/B 先读 [rl/verl/pp3-single-opt/README.md](rl/verl/pp3-single-opt/README.md)。

## 3B/27B veRL 单基座共享 A/B（2026-12-17）

在 3×DGX Spark 上，同一份 BF16 权重、Megatron PP3/TP1/DP1 + 单个 vLLM PP3 rollout 副本、冻结未合并 LoRA，仅切换 `SHARE_MEGATRON_BASE`：

- **3B**：同刻三节点峰值 69.89 → 64.24 GiB（-5.64 GiB / -8.1%），基线增量 48.08 → 42.14 GiB（-12.4%）；`full_determinism=true` 严格组两臂输出逐字一致、全部精度指标逐位相同。
- **27B**：同刻峰值 177.84 → 118.64 GiB（-59.21 GiB / -33.3%），增量 155.60 → 95.94 GiB（-38.3%）；同 BF16 目录对齐样本两臂输出逐字一致、actor 重算指标逐位相同，vLLM `rollout_log_ppl` 差约 `1.1e-3` 且同臂复跑存在非确定性，结论为“未观察到精度退化”，不宣称逐 token 位级一致。
- 共享臂三 rank 均 `copied_base_bytes=0`、`MEGATRON_BASE_AUDIT_OK`；27B 另通过非零 LoRA 训练、checkpoint、新进程 resume/rebind 与固定 greedy。
- 详细报告、数据与三机接入手册见 [rl/verl/pp3-single-opt/README.md](rl/verl/pp3-single-opt/README.md)；完整源码与可复用接入手册同时归档在 `multi-dgx-setup/04-verl训推单副本-优化代码文档/`。

## 代码与实验结构

```text
RSI-agent/
├── rsi/                         # 核心 Python 包
│   ├── env_gen.py / taskbank.py # 外生题目环境、任务池与难度生成
│   ├── grade.py                # 唯一算法判分实现
│   ├── genome.py / engine.py   # harness 基因组与生成执行
│   ├── distill.py / train.py   # verified 解蒸馏与 LoRA 训练
│   ├── orchestrator.py         # 三臂世代编排、晋升与归因
│   └── run_*.py / eval_*.py    # 各轮 SFT、RSI、clean replay 与评估入口
├── lockbox/                     # 防篡改 held-out 评估层
│   ├── heldout_v1.jsonl        # 冻结题库；SHA256 文件随附
│   ├── freeze.py / run_eval.py # 冻结与独立评估入口
│   └── grade_heldout.py        # 对 rsi.grade 的只读包装
├── rl/
│   ├── docs/                   # GRPO/RSI 研究报告
│   ├── experiments/            # 训练配置与实验参数
│   ├── results/                # 统计、比较、成本和结果索引
│   ├── scripts/                # 评测、配对统计、归因与审计工具
│   ├── tests/                  # RL 适配层测试
│   └── verl/                   # veRL 环境、奖励适配、启动脚本、补丁与测试
│       └── pp3-single-opt/     # 3B/27B 单基座共享 A/B 报告、汇总数据、脚本与诊断
├── tests/                      # env_gen、grade、taskbank、timeouts 等核心单元测试
├── data/                       # 冻结学术题库、外部数据与 SFT 数据格式
├── arms/                       # 三臂世代档案；各代保存 genome/samples/eval/lineage 等
├── report/                     # 汇总 JSON、主曲线/归因/成本图及 plot.py
├── run_full_experiment.sh      # 完整实验入口
└── status.py                   # 实验状态查看工具
```

`state/` 与 `scratch/` 是本地运行时目录，分别保存冻结状态、ledger/baseline 和 smoke 临时产物，已被 `.gitignore` 排除；`arms/*/gen_*/adapters/` 的 LoRA 权重也不入库。因此，仓库树描述的是代码与可追溯证据结构，不表示所有本地产物都会出现在 GitHub。

## 运行（用 lora/.venv 的 python）

```bash
PY=/Users/yingwei/Documents/code/lora/.venv/bin/python

# P0（已完成）：标定 → 冻结 → 开环
$PY -m rsi.calibrate --levels 2,3,4,5 --n 36      # 难度标定（一次性）
$PY lockbox/freeze.py --difficulty <d> --n 450     # 冻结 held-out（一次性，人工确认难度后）
$PY -m rsi.p0 --pool 20 --retry 2 --iters 40 --eval-n 60   # 开环 smoke（一条命令验收）
$PY -m rsi.baseline --eval-n 450 --reps 1          # W_base 全量 t=0 锚点

# 测试
$PY -m unittest tests.test_env_gen tests.test_grade
```

P1（单代 dry-run）/ P2（三臂 × 5 代）的编排器见 `rsi/orchestrator.py`（P1 交付）。

## 开发工具与实验对象的区分

用 AI 辅助开发编排器/判分器代码 **不污染实验**：开发工具在改进面之外
（如同 Self-HPO 的作者用电脑写代码不影响其实验纯度）。改进面 = (W, H)：
权重经 LoRA 训练改变，harness 经基因组搜索改变，两者之外的任何东西
（env_gen、grade、held-out、评估协议）在三臂间完全同构、全程冻结。
