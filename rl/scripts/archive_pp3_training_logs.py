#!/usr/bin/env python3
"""Summarize an archived PP3 run without exposing raw completions in git.

The rank-2 logging.jsonl supplies actual per-step gradient and accepted-completion
metrics. DS rejection candidates are not fully logged by ms-swift, so retry
warnings are reported separately and must not be presented as exact rejection counts.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--archive-dir', type=Path, required=True)
    ap.add_argument('--summary-output', type=Path, required=True)
    ap.add_argument('--run-name', required=True)
    ap.add_argument('--run-id', required=True)
    args = ap.parse_args()
    archive = args.archive_dir
    log_path = archive / 'logging.jsonl'
    rows = [r for r in read_jsonl(log_path) if 'iteration' in r]
    if not rows:
        raise RuntimeError(f'no per-step records in {log_path}')
    iterations = [int(r['iteration'].split('/')[0]) for r in rows]
    grad = [float(r.get('grad_norm', 0.0)) for r in rows]
    lengths = [float(r['completions/mean_length']) for r in rows if 'completions/mean_length' in r]
    rank_logs = {}
    warning = 'There are still std=0 groups present after 3 retries'
    for rank in range(3):
        path = archive / f'rank{rank}.log'
        text = path.read_text(errors='replace')
        rank_logs[str(rank)] = {
            'path': str(path),
            'sha256': sha256(path),
            'ds_retry_exhausted_warnings': text.count(warning),
            'exit_markers': re.findall(r'^EXIT:\d+$', text, flags=re.MULTILINE),
        }
    warning_counts = [rank_logs[str(rank)]['ds_retry_exhausted_warnings'] for rank in range(3)]
    synchronized_warning_count = warning_counts[0] if len(set(warning_counts)) == 1 else None
    result = {
        'run_name': args.run_name,
        'run_id': args.run_id,
        'archive_dir': str(archive),
        'logging_jsonl': {'path': str(log_path), 'sha256': sha256(log_path)},
        'scheduled_steps_in_log': max(iterations),
        'logged_steps': len(rows),
        'actual_nonzero_gradient_updates': sum(x > 0 for x in grad),
        'zero_gradient_steps': sum(x == 0 for x in grad),
        'mean_accepted_completion_length_across_logged_steps': sum(lengths) / len(lengths),
        'accepted_completion_length_step_mean_sum': sum(lengths),
        'completion_accounting_boundary': (
            'Rank-2 accepted-batch metrics only. Rejected DS rollouts and all-rank exact generated-token '
            'totals are not present; the step-mean sum is not an exact global generated-token count.'
        ),
        'ds_retry_exhausted_warnings_synchronized': synchronized_warning_count,
        'ds_retry_exhausted_warning_lines_rank_summed_not_unique': sum(warning_counts),
        'ds_rejected_rollout_count': None,
        'ds_accounting_boundary': (
            'Warnings count only groups still at zero reward variance after three retries. Identical '
            'rank-synchronized lines are deduplicated only when all three counts agree; rank-summed lines '
            'are not unique groups. Warnings are not the total number of rejected DS groups or rollouts.'
        ),
        'rank_logs': rank_logs,
        'raw_data_policy': 'Rank logs and logging.jsonl remain outside git; this JSON archives metrics and hashes only.',
    }
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
