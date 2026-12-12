#!/usr/bin/env python3
"""逐题审计：训练增益里的"真数学改进"到底有多少？

转移分解给出净贡献（如 W=+0.81pp），但它聚合了双向流动。本脚本退回到
**逐题层面**回答一个更尖锐的问题：训练后新学会的题里，有多少是基线
"从来没算出过正确值"的题（真数学），多少只是"算对了没交对卷"（格式）。

方法：
  1. 逐题配对基线/训练后两臂的每题正确计数（0..k）。
  2. 强增益 = 基线 0/k -> 训练后 >=2/k。
  3. 对每道强增益题，检查基线全部失败回答中 gold 是否出现过
     （含 LaTeX \\frac{N}{D} 形式的分数、整数/小数变体——只匹配裸分数
     会漏检 LaTeX 写法，已在本实验中实测踩过）。
  4. 三分类：
       gold 从未出现            -> 严格数学改进
       gold 出现过（任一败因）   -> 格式/收尾转化（不算新数学）
  5. --dump 输出题面+两臂回答全文，供人工验算（务必抽查，见 docs/06）。

实测结论（v2 vs init，详见 rl/docs/06）：
  17 道强增益 = 11 格式 + 4 混合 + 6 严格数学；6 道全部手工验算通过，
  修复模式聚类为乘法分解/链式小步/精确分数/最小LCM 四类程序升级。

用法：
  python3 audit_math_improvement.py --baseline DIR --trained DIR [--dump out.txt]
"""
import argparse
import json
import re
from collections import defaultdict
from fractions import Fraction
from pathlib import Path


def gold_patterns(sol) -> list:
    """gold 值的可匹配形式：裸值、分数、LaTeX \\frac{N}{D}、小数变体。"""
    s = str(sol).strip()
    forms = {s}
    try:
        f = Fraction(s)
        if f.denominator == 1:
            forms |= {str(f.numerator), f'{float(f):.1f}', f'{float(f):.2f}'}
        else:
            n, d = f.numerator, f.denominator
            forms |= {f'{n}/{d}', f'{float(f):.4f}',
                      f'\\frac{{{n}}}{{{d}}}', f'\\dfrac{{{n}}}{{{d}}}'}
    except (ValueError, ZeroDivisionError):
        pass
    return [re.escape(x) for x in forms if x]


def gold_found(sol, resp) -> bool:
    if not resp:
        return False
    pats = gold_patterns(sol)
    if not pats:
        return False
    # A digit-only boundary still lets gold "1" match inside "1.5" or "1/2".
    # Treat decimal points and fraction slashes as numeric interiors as well.
    return re.search(r'(?<![\d./])(?:' + '|'.join(pats) + r')(?![\d./])', resp) is not None


def load_counts_and_fails(eval_dir: Path):
    counts, fails, oks = defaultdict(int), defaultdict(list), defaultdict(list)
    for f in sorted(eval_dir.glob('grades-r*.jsonl')):
        r = f.stem.split('-r')[1]
        raw = [json.loads(x) for x in (eval_dir / f'raw-r{r}.jsonl').read_text().splitlines() if x.strip()]
        grades = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        for a, g in zip(raw, grades):
            pid = g['id']
            counts[pid] += int(bool(g['correct']))
            if g['correct']:
                oks[pid].append(a['response'])
            else:
                fails[pid].append((bool(g['flags'].get('parse_fail')),
                                  gold_found(a.get('solution', ''), a['response'] or '')))
    return counts, fails, oks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--baseline', required=True, type=Path)
    ap.add_argument('--trained', required=True, type=Path)
    ap.add_argument('--dump', type=Path, default=None, help='输出逐题全文供人工验算')
    args = ap.parse_args()

    bc, bf, _ = load_counts_and_fails(args.baseline)
    tc, _, toks = load_counts_and_fails(args.trained)
    inputs = {x['id']: x for x in (json.loads(l) for l in (args.baseline / 'input.jsonl').read_text().splitlines() if l.strip())}

    strong = [pid for pid in bc if bc[pid] == 0 and tc[pid] >= 2]
    strict, fmt = [], []
    for pid in strong:
        (fmt if any(g for _, g in bf[pid]) else strict).append(pid)

    print(f'逐题配对审计: {len(bc)} 题')
    print(f'  强增益(基线0/k -> 训练后>=2/k): {len(strong)}')
    print(f'    其中 gold 出现过(格式/收尾): {len(fmt)}')
    print(f'    其中 gold 从未出现(严格数学): {len(strict)}')
    for pid in strict:
        print(f'      {pid} ({inputs[pid].get("template", "?")}): 0/{bc[pid] or "?"} -> {tc[pid]}')

    if args.dump:
        lines = []
        for pid in strict:
            inp = inputs[pid]
            lines.append(f'===== {pid} ({inp.get("template", "?")}) =====')
            lines.append(f'题面: {inp["messages"][1]["content"]}')
            lines.append(f'gold: {inp["solution"]}')
            lines.append(f'-- 训练后正确回答末500字 --')
            resp = next((r for r in toks[pid] if r), '')
            lines.append(resp[-500:])
            lines.append('')
        args.dump.write_text('\n'.join(lines))
        print(f'严格数学题全文已写入 {args.dump}（请人工验算）')


if __name__ == '__main__':
    main()
