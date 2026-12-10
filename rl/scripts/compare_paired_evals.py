#!/usr/bin/env python3
"""Generic paired analysis for two q38_eval.py result directories.

Preserves the frozen protocol: paired problem bootstrap on avg@k and exact
McNemar on rep0. Also reports pass@k overlap so regressions remain visible.
"""
import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path


def read_jsonl(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def load_eval(path):
    summary = json.loads((path / 'summary.json').read_text())
    return {
        'path': path,
        'summary': summary,
        'inputs': read_jsonl(path / 'input.jsonl'),
        'per_problem': read_jsonl(path / 'per_problem.jsonl'),
        'grades': [read_jsonl(path / f'grades-r{r}.jsonl') for r in range(summary['reps'])],
    }


def exact_mcnemar(b, c):
    n = b + c
    if not n:
        return 1.0
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / (2 ** n))


def paired_bootstrap(candidate, baseline, seed=20261205, draws=5000):
    rng = random.Random(seed)
    deltas = [a['mean_accuracy'] - b['mean_accuracy']
              for a, b in zip(candidate['per_problem'], baseline['per_problem'])]
    n = len(deltas)
    observed = sum(deltas) / n
    samples = []
    for _ in range(draws):
        samples.append(sum(deltas[rng.randrange(n)] for _ in range(n)) / n)
    samples.sort()
    return {
        'delta_pp': observed * 100,
        'ci95_pp': [samples[int(0.025 * draws)] * 100,
                    samples[int(0.975 * draws)] * 100],
        'bootstrap_draws': draws,
        'bootstrap_seed': seed,
    }


def arm_metrics(arm):
    per = arm['per_problem']
    grades = arm['grades']
    n = len(per)
    return {
        'n': n,
        'reps': len(grades),
        'accuracy_avg_at_k': sum(x['mean_accuracy'] for x in per) / n,
        'pass_at_k': sum(x['mean_accuracy'] > 0 for x in per) / n,
        'never_correct_at_k': sum(x['mean_accuracy'] == 0 for x in per),
        'always_correct_at_k': sum(x['mean_accuracy'] == 1 for x in per),
        'per_rep_accuracy': [sum(x['correct'] for x in rep) / n for rep in grades],
        'attempt_metrics': arm['summary']['attempt_metrics'],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--baseline', type=Path, required=True)
    ap.add_argument('--candidate', type=Path, required=True)
    ap.add_argument('--baseline-label', default='baseline')
    ap.add_argument('--candidate-label', default='candidate')
    ap.add_argument('--title', default='Paired evaluation')
    ap.add_argument('--allow-generation-budget-mismatch', action='store_true',
                    help='Allow only harness.max_new_tokens to differ; disclose both harnesses')
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()

    baseline = load_eval(args.baseline)
    candidate = load_eval(args.candidate)
    bs, cs = baseline['summary'], candidate['summary']
    assert len(baseline['inputs']) == len(candidate['inputs']) > 0
    assert [x['id'] for x in baseline['inputs']] == [x['id'] for x in candidate['inputs']]
    assert [x['messages'] for x in baseline['inputs']] == [x['messages'] for x in candidate['inputs']]
    for key in ('reps', 'model', 'model_type', 'template'):
        assert bs[key] == cs[key], (key, bs[key], cs[key])
    if args.allow_generation_budget_mismatch:
        bh = dict(bs['harness'])
        ch = dict(cs['harness'])
        assert bh.pop('max_new_tokens') != ch.pop('max_new_tokens')
        assert bh == ch, (bh, ch)
    else:
        assert bs['harness'] == cs['harness'], (bs['harness'], cs['harness'])
    assert bs.get('grader', 'numeric') == cs.get('grader', 'numeric')

    n = len(baseline['inputs'])
    rep0 = Counter()
    for b, c in zip(baseline['grades'][0], candidate['grades'][0]):
        rep0[f"{int(b['correct'])}->{int(c['correct'])}"] += 1
    pass_overlap = Counter()
    for b, c in zip(baseline['per_problem'], candidate['per_problem']):
        pass_overlap[f"{int(b['mean_accuracy'] > 0)}->{int(c['mean_accuracy'] > 0)}"] += 1

    comparison = paired_bootstrap(candidate, baseline)
    comparison['mcnemar_rep0'] = {
        'candidate_correct_baseline_wrong': rep0['0->1'],
        'candidate_wrong_baseline_correct': rep0['1->0'],
        'p_two_sided': exact_mcnemar(rep0['0->1'], rep0['1->0']),
    }
    comparison['rep0_transitions'] = dict(sorted(rep0.items()))
    comparison['pass_at_k_overlap'] = dict(sorted(pass_overlap.items()))
    comparison['pass_at_k_mcnemar'] = {
        'candidate_only': pass_overlap['0->1'],
        'baseline_only': pass_overlap['1->0'],
        'p_two_sided': exact_mcnemar(pass_overlap['0->1'], pass_overlap['1->0']),
    }
    protocol = {'n': n, 'reps': bs['reps'], 'harness': bs['harness'],
                'grader': bs.get('grader', 'numeric'), 'model': bs['model']}
    if args.allow_generation_budget_mismatch:
        protocol['candidate_harness'] = cs['harness']
    report = {
        'title': args.title,
        'protocol': protocol,
        'baseline': {'label': args.baseline_label, 'dir': str(args.baseline), **arm_metrics(baseline)},
        'candidate': {'label': args.candidate_label, 'dir': str(args.candidate), **arm_metrics(candidate)},
        'candidate_minus_baseline': comparison,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')

    b, c, d = report['baseline'], report['candidate'], comparison
    k = bs['reps']
    lines = [f'# {args.title}', '',
             f"n={n}，avg@{k}，H0-core，无工具；bootstrap按题配对，McNemar使用rep0。", '',
             '| 臂 | avg@k | pass@k | 三次全错 | 三次全对 |',
             '|---|---:|---:|---:|---:|',
             f"| {b['label']} | {b['accuracy_avg_at_k']*100:.2f}% | {b['pass_at_k']*100:.2f}% | {b['never_correct_at_k']} | {b['always_correct_at_k']} |",
             f"| {c['label']} | {c['accuracy_avg_at_k']*100:.2f}% | {c['pass_at_k']*100:.2f}% | {c['never_correct_at_k']} | {c['always_correct_at_k']} |",
             '',
             f"**{c['label']} − {b['label']}：{d['delta_pp']:+.2f}pp，"
             f"95% CI [{d['ci95_pp'][0]:+.2f}, {d['ci95_pp'][1]:+.2f}]pp；"
             f"McNemar p={d['mcnemar_rep0']['p_two_sided']:.4g}。**", '',
             f"rep0：基线错→候选对 {rep0['0->1']}，基线对→候选错 {rep0['1->0']}；"
             f"pass@{k}：仅候选可解 {pass_overlap['0->1']}，仅基线可解 {pass_overlap['1->0']}。"]
    args.output.with_suffix('.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
