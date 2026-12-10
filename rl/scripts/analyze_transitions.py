#!/usr/bin/env python3
"""C/T/F/W 错误转移分解：GRPO 的提升到底来自格式还是数学？

背景：GRPO 相对基线的总提升混杂了「格式合规」与「真实数学」两种来源。
本脚本按逐回答配对分解净贡献（方法见 rl/docs/02-attribution-method.md）。

类别定义（对每个生成回答）：
  C = correct                     判分正确
  T = parse_fail 且 retokenize 后 >= cap-1 token   截断（预算不足的代理）
  F = parse_fail 且未触顶                            格式失败（多为没写 \\boxed）
  W = 可解析但答案错误                               数学错误

净贡献: 对类别 X, net(X) = (X->C 计数 - C->X 计数) / N * 100 pp
判定经验: 只有 W 的净贡献才是「数学能力」的证据（F/T 是格式/预算）。

输入目录结构（由 lockbox/q38_eval.py 产出）：
  input.jsonl, raw-r{0..k-1}.jsonl, grades-r{0..k-1}.jsonl

用法：
  python3 analyze_transitions.py \
      --baseline /path/to/eval-init --trained /path/to/eval-grpo \
      --tokenizer /path/to/Qwen2.5-3B-Instruct --cap 768

实际用途（本目录 results/ 中的所有分解都由此方法产出）：
  - v1 (768训练) : init->grpo768  W = -0.74pp  （格式假提升实锤）
  - v2 (文献配方): init->v2      W = +0.81pp  （数学首次转正）
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path


def load_arm(eval_dir: Path, tok, cap: int):
    rows = []
    for r in range(3):
        raw = [json.loads(x) for x in (eval_dir / f'raw-r{r}.jsonl').read_text().splitlines() if x.strip()]
        grades = [json.loads(x) for x in (eval_dir / f'grades-r{r}.jsonl').read_text().splitlines() if x.strip()]
        if len(raw) != len(grades):
            raise SystemExit(f'{eval_dir}/rep{r}: raw/grades 行数不一致')
        for a, g in zip(raw, grades):
            if g['correct']:
                cat = 'C'
            elif g['flags'].get('parse_fail'):
                n_tok = len(tok(a['response'])['input_ids']) if a.get('response') else 0
                cat = 'T' if n_tok >= cap - 1 else 'F'
            else:
                cat = 'W'
            rows.append({'rep': r, 'id': g['id'], 'cat': cat, 'correct': bool(g['correct'])})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--baseline', required=True, type=Path, help='基线 eval 目录')
    ap.add_argument('--trained', required=True, type=Path, help='训练后 eval 目录')
    ap.add_argument('--tokenizer', required=True, help='分词器路径（T 类别 retokenize 用）')
    ap.add_argument('--cap', type=int, default=768, help='baseline completion token 预算')
    ap.add_argument('--trained_cap', type=int, default=None, help='训练臂completion token预算（默认同baseline）')
    ap.add_argument('--out', type=Path, default=None, help='结果 JSON 输出路径')
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)

    a = load_arm(args.baseline, tok, args.cap)
    trained_cap = args.trained_cap or args.cap
    b = load_arm(args.trained, tok, trained_cap)
    if len(a) != len(b):
        raise SystemExit('两臂样本数不一致，无法逐回答配对')

    n = len(a)
    cnt = defaultdict(int)
    for x in a:
        cnt[f'base_{x["cat"]}'] += 1
    for y in b:
        cnt[f'train_{y["cat"]}'] += 1
    tr = defaultdict(int)
    for x, y in zip(a, b):
        tr[f'{x["cat"]}->{y["cat"]}'] += 1

    delta_pp = (sum(y['correct'] for y in b) - sum(x['correct'] for x in a)) / n * 100
    contrib = {}
    for cat in 'TFW':
        contrib[cat] = round((tr.get(f'{cat}->C', 0) - tr.get(f'C->{cat}', 0)) / n * 100, 2)

    out = {
        'protocol': (f'{n} attempts ({n // 3} x 3), baseline_cap={args.cap}, trained_cap={trained_cap}; '
                     f'T=parse_fail retokenized >= cap-1 tok'),
        'baseline_dir': str(args.baseline), 'trained_dir': str(args.trained),
        'baseline_counts': {k: cnt[f'base_{k}'] for k in 'CTFW'},
        'trained_counts': {k: cnt[f'train_{k}'] for k in 'CTFW'},
        'delta_pp': round(delta_pp, 2),
        'net_pp_contribution': contrib,
        'transition_counts': {k: v for k, v in sorted(tr.items()) if v},
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if args.out:
        args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
