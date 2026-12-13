#!/usr/bin/env python3
"""Aggregate completion-token cost and paired output agreement for two eval arms.

Raw responses are read only from eval directories; the JSON output contains
aggregate metrics and never response text.
"""
import argparse
import json
import statistics
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_responses(eval_dir):
    summary = json.loads((eval_dir / 'summary.json').read_text())
    return summary, [
        [row.get('response') or '' for row in read_jsonl(eval_dir / f'raw-r{rep}.jsonl')]
        for rep in range(summary['reps'])
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline', required=True, type=Path)
    parser.add_argument('--candidate', required=True, type=Path)
    parser.add_argument('--baseline-label', default='baseline')
    parser.add_argument('--candidate-label', default='candidate')
    parser.add_argument('--tokenizer', required=True)
    parser.add_argument('--cap', required=True, type=int)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()

    baseline_summary, baseline_reps = load_responses(args.baseline)
    candidate_summary, candidate_reps = load_responses(args.candidate)
    assert len(baseline_reps) == len(candidate_reps)
    assert [len(x) for x in baseline_reps] == [len(x) for x in candidate_reps]
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)

    def flatten(reps):
        return [text for rep in reps for text in rep]

    baseline = flatten(baseline_reps)
    candidate = flatten(candidate_reps)

    def metrics(texts):
        counts = [len(tokenizer(text, add_special_tokens=False)['input_ids']) for text in texts]
        return {
            'n': len(texts),
            'completion_tokens_total': sum(counts),
            'completion_tokens_mean': statistics.fmean(counts),
            'median': float(np.median(counts)),
            'p90': float(np.percentile(counts, 90, method='higher')),
            'p95': float(np.percentile(counts, 95, method='higher')),
            'max': max(counts),
            'at_or_above_cap_minus_1': sum(count >= args.cap - 1 for count in counts),
        }

    exact_by_rep = []
    whitespace_by_rep = []
    for baseline_rep, candidate_rep in zip(baseline_reps, candidate_reps):
        exact_by_rep.append(sum(a == b for a, b in zip(baseline_rep, candidate_rep)) / len(baseline_rep))
        whitespace_by_rep.append(sum(' '.join(a.split()) == ' '.join(b.split())
                                     for a, b in zip(baseline_rep, candidate_rep)) / len(baseline_rep))
    baseline_metrics = metrics(baseline)
    candidate_metrics = metrics(candidate)
    result = {
        'scope': f'{len(baseline_reps)} reps, {args.cap} completion cap; tokenizer completion-token cost and paired output agreement',
        'protocol': {
            'baseline_dir': str(args.baseline),
            'candidate_dir': str(args.candidate),
            'tokenizer': args.tokenizer,
            'cap': args.cap,
            'reps': len(baseline_reps),
        },
        'arms': {
            args.baseline_label: baseline_metrics,
            args.candidate_label: candidate_metrics,
        },
        'token_change_candidate_vs_baseline': (
            candidate_metrics['completion_tokens_total'] / baseline_metrics['completion_tokens_total'] - 1
        ),
        'output_agreement': {
            'exact_all_attempts': sum(a == b for a, b in zip(baseline, candidate)) / len(baseline),
            'whitespace_normalized_all_attempts': (
                sum(' '.join(a.split()) == ' '.join(b.split()) for a, b in zip(baseline, candidate)) / len(baseline)
            ),
            'exact_by_rep': exact_by_rep,
            'whitespace_normalized_by_rep': whitespace_by_rep,
        },
        'baseline_label': args.baseline_label,
        'candidate_label': args.candidate_label,
        'raw_data_policy': 'No response text or per-response hashes are emitted.',
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
