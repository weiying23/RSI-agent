#!/usr/bin/env python3
"""Paired final comparison for SFT vs GRPO on the frozen held-out set."""
import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path


def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def load_eval(root, name):
    d = Path(root) / name
    summary = json.loads((d / 'summary.json').read_text())
    return {'name': name, 'summary': summary, 'inputs': read_jsonl(d / 'input.jsonl'),
            'per_problem': read_jsonl(d / 'per_problem.jsonl'),
            'grades': [read_jsonl(d / f'grades-r{r}.jsonl') for r in range(summary['reps'])]}


def exact_mcnemar(b, c):
    n = b + c
    if not n:
        return 1.0
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / (2 ** n))


def bootstrap_delta(a, b, indices, reps=5000, seed=20261205):
    rng = random.Random(seed)
    n = len(indices)
    observed = sum(a['per_problem'][i]['mean_accuracy'] - b['per_problem'][i]['mean_accuracy'] for i in indices) / n
    samples = []
    for _ in range(reps):
        draw = [indices[rng.randrange(n)] for _ in range(n)]
        samples.append(sum(a['per_problem'][i]['mean_accuracy'] - b['per_problem'][i]['mean_accuracy'] for i in draw) / n)
    samples.sort()
    return {'delta_pp': observed * 100,
            'ci95_pp': [samples[int(0.025 * reps)] * 100, samples[int(0.975 * reps)] * 100]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--tag', choices=['q25', 'q38'], required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    baseline = f'heldout-{args.tag}-sft-h0core-k3'
    grpo = f'heldout-{args.tag}-grpo-h0core-k3'
    hard = set(json.loads((args.root / 'experiment.json').read_text())['hard_template_selection']['templates'])
    arms = {'sft': load_eval(args.root / 'eval', baseline), 'grpo': load_eval(args.root / 'eval', grpo)}
    ref = arms['sft']
    ids = [x['id'] for x in ref['inputs']]
    assert len(ids) == 450
    for arm in arms.values():
        assert [x['id'] for x in arm['inputs']] == ids
        assert arm['summary']['harness'] == ref['summary']['harness']
        assert arm['summary']['reps'] == ref['summary']['reps']
        assert arm['summary']['model'] == ref['summary']['model']
    groups = {'all': list(range(450)),
              'hard': [i for i, x in enumerate(ref['inputs']) if x['template'] in hard],
              'easy': [i for i, x in enumerate(ref['inputs']) if x['template'] not in hard]}
    report = {'tag': args.tag, 'model': ref['summary']['model'], 'harness': ref['summary']['harness'],
              'reps': ref['summary']['reps'], 'groups': {}, 'paired_comparisons': {}}
    for group, indices in groups.items():
        report['groups'][group] = {'n': len(indices), 'arms': {}}
        for name, arm in arms.items():
            acc = sum(arm['per_problem'][i]['mean_accuracy'] for i in indices) / len(indices)
            flat = [arm['grades'][r][i] for i in indices for r in range(ref['summary']['reps'])]
            report['groups'][group]['arms'][name] = {
                'accuracy_avg_at_3': acc,
                'parse_fail_rate': sum(x['flags']['parse_fail'] for x in flat) / len(flat),
                'multi_boxed_rate': sum(x['flags']['multi_boxed'] for x in flat) / len(flat)}
        a, b = arms['grpo'], arms['sft']
        transitions = defaultdict(int)
        for i in indices:
            transitions[f"{int(b['grades'][0][i]['correct'])}->{int(a['grades'][0][i]['correct'])}"] += 1
        report['paired_comparisons'][f'{group}:grpo-minus-sft'] = {
            **bootstrap_delta(a, b, indices),
            'mcnemar_rep0': {'b_grpo1_sft0': transitions['0->1'], 'c_grpo0_sft1': transitions['1->0'],
                              'p_two_sided': exact_mcnemar(transitions['0->1'], transitions['1->0'])},
            'rep0_transitions': dict(transitions)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    lines = [f'# {args.tag}：SFT vs GRPO', '', f"模型：`{report['model']}`；固定 H0-core，avg@{ref['summary']['reps']}。", '',
             '| 子集 | n | SFT | GRPO | GRPO-SFT Δpp | 95% CI (pp) | McNemar rep0 p |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for group in ('hard', 'easy', 'all'):
        vals = report['groups'][group]
        comp = report['paired_comparisons'][f'{group}:grpo-minus-sft']
        lines.append(f"| {group} | {vals['n']} | {100*vals['arms']['sft']['accuracy_avg_at_3']:.2f}% | "
                     f"{100*vals['arms']['grpo']['accuracy_avg_at_3']:.2f}% | {comp['delta_pp']:+.2f} | "
                     f"[{comp['ci95_pp'][0]:+.2f}, {comp['ci95_pp'][1]:+.2f}] | {comp['mcnemar_rep0']['p_two_sided']:.4g} |")
    args.output.with_suffix('.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
