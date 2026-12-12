#!/usr/bin/env python3
"""Build a frozen 90-question future promo set from promo40 + probe50.

The historical promo40 and the 1410 training pool are left unchanged. Probe50 has
been used in earlier diagnostics, so promo90 is a larger selection set, not a new
independent test set. Held-out overlap is forbidden by both ID and prompt text.
"""
import hashlib
import json
from pathlib import Path


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root = Path(__file__).resolve().parents[3]
    data = root / 'rsi-q38'
    promo_path = data / 'promo.jsonl'
    probe_path = data / 'probe.jsonl'
    pool_path = data / 'train-pool-v2.jsonl'
    heldout_path = root / 'RSI-agent/lockbox/heldout_v1.jsonl'
    promo = read_jsonl(promo_path)
    probe = read_jsonl(probe_path)
    pool = read_jsonl(pool_path)
    heldout = read_jsonl(heldout_path)
    assert len(promo) == 40 and len(probe) == 50 and len(pool) == 1410 and len(heldout) == 450
    rows = promo + probe
    ids = [r['id'] for r in rows]
    prompts = [json.dumps(r['messages'], ensure_ascii=False, sort_keys=True) for r in rows]
    assert len(set(ids)) == len(ids) == 90
    assert len(set(prompts)) == len(prompts) == 90
    heldout_ids = {r['id'] for r in heldout}
    heldout_questions = {r['question'] for r in heldout}
    promo_questions = {r['messages'][-1]['content'] for r in rows}
    pool_ids = {r['id'] for r in pool}
    pool_questions = {r['messages'][-1]['content'] for r in pool}
    assert not (set(ids) & heldout_ids)
    assert not (promo_questions & heldout_questions)
    assert not (set(ids) & pool_ids)
    assert not (promo_questions & pool_questions)
    output = data / 'promo90.jsonl'
    output.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    assert read_jsonl(output) == rows
    manifest = {
        'name': 'promo90',
        'purpose': 'future checkpoint selection only; not a performance test set',
        'construction': 'historical promo40 followed by probe50, preserving row order and content',
        'n': 90,
        'sources': {
            'promo40': {'path': str(promo_path), 'n': 40, 'sha256': sha256(promo_path)},
            'probe50': {'path': str(probe_path), 'n': 50, 'sha256': sha256(probe_path)},
        },
        'output': {'path': str(output), 'n': 90, 'sha256': sha256(output)},
        'train_pool_unchanged': {'path': str(pool_path), 'n': 1410, 'sha256': sha256(pool_path)},
        'heldout': {'path': str(heldout_path), 'n': 450, 'sha256': sha256(heldout_path)},
        'overlap_checks': {
            'heldout_id_overlap': 0,
            'heldout_prompt_overlap': 0,
            'train_pool_id_overlap': 0,
            'train_pool_prompt_overlap': 0,
            'within_promo90_duplicate_ids': 0,
            'within_promo90_duplicate_prompts': 0,
        },
        'boundary': (
            'R1 selection remains historical promo40. Promo90 applies only to future experiments. '
            'Probe50 participated in earlier diagnostics, so promo90 reduces sampling variance but is '
            'not a pristine generalization test.'
        ),
    }
    result = root / 'RSI-agent/rl/results/promo90-selection-set.json'
    result.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
