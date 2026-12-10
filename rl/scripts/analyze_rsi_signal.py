#!/usr/bin/env python3
"""Audit binary vs v2 multi-component GRPO signal on fixed re-rollout groups."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
LEARNING = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(LEARNING / 'ms-swift-main'))
from rsi.grade import grade_one  # noqa: E402

_spec = importlib.util.spec_from_file_location('rsi_reward_v2', REPO / 'rl/scripts/q38-rsi-reward-v2.py')
_reward_v2 = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_reward_v2)
_gold_appears = _reward_v2._gold_appears


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('eval_dir', type=Path)
    ap.add_argument('--output', type=Path, default=None)
    args = ap.parse_args()
    root = args.eval_dir
    rows = read_jsonl(root / 'input.jsonl')
    raw_by_rep = [read_jsonl(root / f'raw-r{r}.jsonl') for r in range(3)]
    assert all(len(raw) == len(rows) for raw in raw_by_rep)

    groups = []
    template_counts = defaultdict(Counter)
    counts = Counter()
    reward_hist = Counter()
    for i, row in enumerate(rows):
        responses = [raw[i]['response'] for raw in raw_by_rep]
        graded = [grade_one(str(row['solution']), response) for response in responses]
        binary = [float(result['correct']) for result in graded]
        multi = []
        for result, response in zip(graded, responses):
            if result['correct']:
                reward = 1.0
            elif _gold_appears(str(row['solution']), response):
                reward = 0.2
            elif not result['flags']['parse_fail']:
                reward = 0.05
            else:
                reward = 0.0
            multi.append(reward)
            reward_hist[str(reward)] += 1
        n_correct = int(sum(binary))
        binary_nonzero = 0 < n_correct < 3
        multi_nonzero = len(set(multi)) > 1
        if n_correct == 3:
            category = 'all_correct'
        elif n_correct == 0:
            category = 'all_wrong'
        else:
            category = 'binary_mixed'
        signal = ('both' if multi_nonzero else 'binary_only') if binary_nonzero else (
            'multi_only' if multi_nonzero else 'none')
        counts[f'category:{category}'] += 1
        counts[f'signal:{signal}'] += 1
        counts[f'template:{row.get("template", "unknown")}:{category}'] += 1
        counts[f'template:{row.get("template", "unknown")}:{signal}'] += 1
        template_counts[row.get('template', 'unknown')]['n'] += 1
        template_counts[row.get('template', 'unknown')][category] += 1
        template_counts[row.get('template', 'unknown')][signal] += 1
        groups.append({'id': row.get('id', str(i)), 'template': row.get('template'),
                       'binary_rewards': binary, 'multi_rewards': multi,
                       'category': category, 'signal': signal})

    n = len(rows)
    summary = {
        'eval_dir': str(root),
        'n': n,
        'group_size': 3,
        'input_sha256': hashlib.sha256((root / 'input.jsonl').read_bytes()).hexdigest(),
        'raw_sha256': {f'raw-r{r}.jsonl': hashlib.sha256((root / f'raw-r{r}.jsonl').read_bytes()).hexdigest()
                       for r in range(3)},
        'counts': {
            'binary_mixed': counts['category:binary_mixed'],
            'all_correct': counts['category:all_correct'],
            'all_wrong': counts['category:all_wrong'],
            'both_nonzero': counts['signal:both'],
            'multi_only_nonzero': counts['signal:multi_only'],
            'no_signal': counts['signal:none'],
        },
        'rates': {
            'binary_mixed': counts['category:binary_mixed'] / n,
            'multi_nonzero': (counts['signal:both'] + counts['signal:multi_only']) / n,
            'multi_only_nonzero': counts['signal:multi_only'] / n,
            'no_signal': counts['signal:none'] / n,
        },
        'reward_hist': dict(sorted(reward_hist.items())),
        'by_template': {k: dict(v) for k, v in sorted(template_counts.items())},
    }
    out = args.output or root / 'signal-audit.json'
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    write_jsonl(out.with_suffix('.jsonl'), groups)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
