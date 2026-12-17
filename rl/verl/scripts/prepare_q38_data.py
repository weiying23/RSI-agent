#!/usr/bin/env python3
"""Convert a frozen q38 JSONL training pool to verl's Parquet schema."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def convert(rows, data_source):
    converted = []
    ids = set()
    for index, row in enumerate(rows):
        assert row['id'] not in ids, f"duplicate id: {row['id']}"
        ids.add(row['id'])
        assert row['messages'] and row['solution'] is not None
        converted.append({
            'data_source': data_source,
            'prompt': row['messages'],
            'ability': 'math',
            'reward_model': {'style': 'rule', 'ground_truth': str(row['solution'])},
            'extra_info': {
                'split': 'train',
                'index': index,
                'id': row['id'],
                'template': row.get('template'),
                'difficulty': row.get('difficulty'),
            },
        })
    return converted


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--heldout', type=Path, required=True)
    ap.add_argument('--data-source', default='q38/arithmetic')
    args = ap.parse_args()
    rows = read_jsonl(args.input)
    heldout = read_jsonl(args.heldout)
    assert rows and heldout
    heldout_ids = {r['id'] for r in heldout}
    heldout_questions = {r['question'] for r in heldout}
    assert not ({r['id'] for r in rows} & heldout_ids), 'train/heldout ID overlap'
    assert not ({r['messages'][-1]['content'] for r in rows} & heldout_questions), 'train/heldout question overlap'
    converted = convert(rows, args.data_source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(converted).to_parquet(args.output, index=False)
    restored = pd.read_parquet(args.output)
    assert len(restored) == len(rows)
    assert list(restored['extra_info'].map(lambda x: x['id'])) == [r['id'] for r in rows]
    manifest = {
        'backend': 'verl',
        'source': {'path': str(args.input), 'sha256': sha256(args.input), 'rows': len(rows)},
        'heldout': {'path': str(args.heldout), 'sha256': sha256(args.heldout), 'id_overlap': 0, 'question_overlap': 0},
        'output': {'path': str(args.output), 'sha256': sha256(args.output), 'rows': len(restored)},
        'data_source': args.data_source,
        'reward_entrypoint': 'rl/verl/rewards/q38_reward.py:compute_score',
    }
    manifest_path = args.output.with_suffix('.manifest.json')
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
