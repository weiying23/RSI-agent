#!/usr/bin/env python3
"""Stratify pool1410 evaluations by the exact accepted-update question IDs.

Exposure is checkpoint-specific: the main pool evaluations use v2@500, C1@400,
and C2@400, so only accepted groups up to those checkpoints count. Rejected
rollout candidates were not logged; "never accepted" is not "never generated".
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path


def read_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def exact_mcnemar(b, c):
    n = b + c
    if not n:
        return 1.0
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / (2 ** n))


def load_eval(path):
    rows = read_jsonl(path / 'per_problem.jsonl')
    return {row['id']: row for row in rows}


def metrics(arms, ids):
    ids = list(ids)
    out = {'n': len(ids)}
    for name, rows in arms.items():
        selected = [rows[i] for i in ids]
        out[name] = {
            'avg_at_3': sum(sum(r['correct_by_rep']) for r in selected) / (3 * len(ids)),
            'pass_at_3': sum(any(r['correct_by_rep']) for r in selected) / len(ids),
            'never_correct_at_3': sum(not any(r['correct_by_rep']) for r in selected),
            'always_correct_at_3': sum(all(r['correct_by_rep']) for r in selected),
        }
    return out


def paired(arms, candidate, baseline, ids, draws, seed):
    ids = list(ids)
    n = len(ids)
    a = [arms[candidate][i]['correct_by_rep'] for i in ids]
    b = [arms[baseline][i]['correct_by_rep'] for i in ids]
    differences = [(sum(x) - sum(y)) / 3 for x, y in zip(a, b)]
    rng = random.Random(seed)
    boot = []
    for _ in range(draws):
        boot.append(sum(differences[rng.randrange(n)] for _ in range(n)) / n * 100)
    boot.sort()
    ca = [bool(x[0]) for x in a]
    cb = [bool(y[0]) for y in b]
    pa = [any(x) for x in a]
    pb = [any(y) for y in b]
    return {
        'delta_pp': sum(differences) / n * 100,
        'ci95_pp': [boot[int(0.025 * draws)], boot[int(0.975 * draws)]],
        'bootstrap_draws': draws,
        'bootstrap_seed': seed,
        'mcnemar_rep0': {
            'candidate_correct_baseline_wrong': sum(x and not y for x, y in zip(ca, cb)),
            'candidate_wrong_baseline_correct': sum(y and not x for x, y in zip(ca, cb)),
            'p_two_sided': exact_mcnemar(sum(x and not y for x, y in zip(ca, cb)),
                                         sum(y and not x for x, y in zip(ca, cb))),
        },
        'pass_delta_pp': (sum(pa) - sum(pb)) / n * 100,
        'pass_at_k_mcnemar': {
            'candidate_only': sum(x and not y for x, y in zip(pa, pb)),
            'baseline_only': sum(y and not x for x, y in zip(pa, pb)),
            'p_two_sided': exact_mcnemar(sum(x and not y for x, y in zip(pa, pb)),
                                         sum(y and not x for x, y in zip(pa, pb))),
        },
    }


def pct(x):
    return f'{100 * x:.2f}%'


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[3]
    ap.add_argument('--learning-root', type=Path, default=root)
    ap.add_argument('--draws', type=int, default=5000)
    ap.add_argument('--seed', type=int, default=20261205)
    args = ap.parse_args()
    learning = args.learning_root
    recovered = learning / 'RSI-agent/rl/results/recovered-training-logs'
    eval_root = learning / 'rsi-q38/eval'
    checkpoint_steps = {'v2': 500, 'C1': 400, 'C2': 400}
    eval_dirs = {
        'init': 'pool1410-q25-init-h0core-k3',
        'v2': 'pool1410-q25-grpo-v2-h0core-k3',
        'C1': 'pool1410-q25-C1-binary-h0core-k3',
        'C2': 'pool1410-q25-C2-no-partial-h0core-k3',
    }
    arms = {name: load_eval(eval_root / directory) for name, directory in eval_dirs.items()}
    all_ids = list(arms['init'])
    assert len(all_ids) == 1410
    assert all(set(rows) == set(all_ids) for rows in arms.values())
    accepted = {}
    for name, steps in checkpoint_steps.items():
        rows = read_jsonl(recovered / name / 'replay500.jsonl')[:steps]
        assert len(rows) == steps
        accepted[name] = set(row['id'] for row in rows)
        assert accepted[name] <= set(all_ids)

    strata = {
        'all_pool': set(all_ids),
        'v2_accepted': accepted['v2'],
        'v2_never_accepted': set(all_ids) - accepted['v2'],
        'C1_at_400_accepted': accepted['C1'],
        'C1_at_400_never_accepted': set(all_ids) - accepted['C1'],
        'C2_at_400_accepted': accepted['C2'],
        'C2_at_400_never_accepted': set(all_ids) - accepted['C2'],
        'v2_and_C1_accepted': accepted['v2'] & accepted['C1'],
        'v2_only_vs_C1': accepted['v2'] - accepted['C1'],
        'C1_only_vs_v2': accepted['C1'] - accepted['v2'],
        'neither_v2_nor_C1': set(all_ids) - accepted['v2'] - accepted['C1'],
        'accepted_by_all_three': set.intersection(*accepted.values()),
        'never_accepted_by_any_evaluated_checkpoint': set(all_ids) - set.union(*accepted.values()),
    }
    # Preserve pool order rather than set order for deterministic output/bootstrap.
    strata = {name: [i for i in all_ids if i in ids] for name, ids in strata.items()}
    comparisons = [('C1', 'v2'), ('C2', 'v2'), ('v2', 'init'), ('C1', 'init')]
    results = {}
    for stratum, ids in strata.items():
        assert ids
        results[stratum] = {'metrics': metrics(arms, ids), 'paired': {}}
        for candidate, baseline in comparisons:
            key = f'{candidate}_minus_{baseline}'
            results[stratum]['paired'][key] = paired(arms, candidate, baseline, ids, args.draws, args.seed)

    output = {
        'protocol': 'pool1410, avg@3/pass@3, 768 tokens, H0-core; paired by question',
        'evaluated_checkpoint_steps': checkpoint_steps,
        'accepted_unique_at_evaluated_checkpoint': {k: len(v) for k, v in accepted.items()},
        'statistical_note': ('Post-hoc exposure strata; CIs are unadjusted paired percentile bootstraps. '
                             'McNemar uses rep0. Never accepted means no accepted update group at the evaluated '
                             'checkpoint, not no generation exposure: rejected dynamic-sampling candidates were not saved.'),
        'strata': results,
    }
    out_json = learning / 'RSI-agent/rl/results/pool1410-training-exposure.json'
    out_md = out_json.with_suffix('.md')
    out_json.write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    lines = [
        '# 1410训练接受题流分层（按实际评测checkpoint）', '',
        '> 事后分层；CI未做多重比较校正。未接受不等于未生成：被DS拒绝的候选rollout未保存。', '',
        '| 分层 | n | v2 avg | C1 avg | C1−v2 [95% CI] | rep0 p | pass差 |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for name in ('v2_and_C1_accepted', 'v2_only_vs_C1', 'C1_only_vs_v2', 'neither_v2_nor_C1'):
        r = results[name]
        m = r['metrics']
        p = r['paired']['C1_minus_v2']
        lines.append(f"| {name} | {m['n']} | {pct(m['v2']['avg_at_3'])} | {pct(m['C1']['avg_at_3'])} | "
                     f"{p['delta_pp']:+.2f}pp [{p['ci95_pp'][0]:+.2f},{p['ci95_pp'][1]:+.2f}] | "
                     f"{p['mcnemar_rep0']['p_two_sided']:.4g} | {p['pass_delta_pp']:+.2f}pp |")
    lines += ['', '## 三个已评测checkpoint均未接受的题', '']
    name = 'never_accepted_by_any_evaluated_checkpoint'
    r = results[name]
    m = r['metrics']
    lines += [
        f"n={m['n']}。", '',
        '| 模型 | avg@3 | pass@3 | 三次全错 | 三次全对 |',
        '|---|---:|---:|---:|---:|',
    ]
    for arm in ('init', 'v2', 'C1', 'C2'):
        x = m[arm]
        lines.append(f"| {arm} | {pct(x['avg_at_3'])} | {pct(x['pass_at_3'])} | "
                     f"{x['never_correct_at_3']} | {x['always_correct_at_3']} |")
    for candidate, baseline in comparisons:
        p = r['paired'][f'{candidate}_minus_{baseline}']
        lines.append(f"\n{candidate}−{baseline}：{p['delta_pp']:+.2f}pp "
                     f"[{p['ci95_pp'][0]:+.2f},{p['ci95_pp'][1]:+.2f}]，"
                     f"rep0 p={p['mcnemar_rep0']['p_two_sided']:.4g}；pass {p['pass_delta_pp']:+.2f}pp。")
    lines += ['', '## 各checkpoint实际接受组覆盖', '',
              '| 模型 | 评测checkpoint | 接受组 | 唯一题 |',
              '|---|---:|---:|---:|']
    for arm, steps in checkpoint_steps.items():
        lines.append(f'| {arm} | {steps} | {steps} | {len(accepted[arm])} |')
    out_md.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(out_md.read_text())


if __name__ == '__main__':
    main()
