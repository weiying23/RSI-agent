#!/usr/bin/env python3
"""pass@k 采样天花板分析：RL 放大的能力上限就是模型自己的采样分布。

avg@k 是「平均正确率」（训练直接优化的目标）；pass@k 是「k 次采样至少一次
正确的题目比例」。GRPO 这类 on-policy RL 理论上只能把 avg@1 推向 pass@k，
不能凭空创造采样分布里不存在的解法。因此：

  - 训练后 pass@k 不动、avg@k 上升  =>  只是「一致性提升」（把偶尔对变总对）
  - 训练后 pass@k 本身上升           =>  「可解集合扩大」，真实能力扩展的证据

本目录的实测结论（k=3, 450题, 详见 rl/docs/05）：
  init 89.56% -> v1 92.00% (纹丝不动区间) -> v2 93.11% (首次突破)
  27B 参照: 99.33-99.56% （3B 与 27B 的差距主要是采样天花板差距）

输入：eval 目录下的 per_problem.jsonl（由 lockbox/q38_eval.py 产出，
每行含 id 与 mean_accuracy 字段）。

用法：
  python3 analyze_passk.py eval-dir1 [eval-dir2 ...]
"""
import json
import sys
from pathlib import Path


def analyze(eval_dir: Path):
    per = [json.loads(x) for x in (eval_dir / 'per_problem.jsonl').read_text().splitlines() if x.strip()]
    n = len(per)
    avg = sum(x['mean_accuracy'] for x in per) / n
    k = len(list(eval_dir.glob('grades-r*.jsonl')))  # 重复轮数
    passk = sum(1 for x in per if x['mean_accuracy'] > 0) / n
    return avg, passk, k, n


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    for d in sys.argv[1:]:
        p = Path(d)
        avg, passk, k, n = analyze(p)
        print(f'{p.name:48s} avg@{k}={avg*100:6.2f}%  pass@{k}={passk*100:6.2f}%  (n={n})')


if __name__ == '__main__':
    main()
