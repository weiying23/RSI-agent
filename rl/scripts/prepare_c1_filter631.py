#!/usr/bin/env python3
"""Prepare the exploratory C1 policy-dependent 631-question training subset."""
import collections
import hashlib
import json
from pathlib import Path


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root = Path(__file__).resolve().parents[3]
    repo = root / 'RSI-agent'
    pool_path = root / 'rsi-q38/train-pool-v2.jsonl'
    audit_path = repo / 'rl/results/rsi-r0-C1-signal-audit.jsonl'
    heldout_path = repo / 'lockbox/heldout_v1.jsonl'
    pool = read_jsonl(pool_path)
    audit = read_jsonl(audit_path)
    heldout = read_jsonl(heldout_path)
    assert len(pool) == len(audit) == 1410 and len(heldout) == 450
    categories = {r['id']: r['category'] for r in audit}
    assert len(categories) == len(pool)
    assert set(categories) == {r['id'] for r in pool}
    assert collections.Counter(categories.values()) == {
        'all_correct': 779, 'binary_mixed': 556, 'all_wrong': 75,
    }
    keep = {'binary_mixed', 'all_wrong'}
    rows = [r for r in pool if categories[r['id']] in keep]
    assert len(rows) == 631
    assert len({r['id'] for r in rows}) == 631
    assert not ({r['id'] for r in rows} & {r['id'] for r in heldout})
    output = root / 'rsi-q38/train-pool-C1-binary-mixed-all-wrong-631.jsonl'
    output.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    assert read_jsonl(output) == rows
    result = {
        'name': 'R1-Filter631',
        'status': 'prepared_exploratory_pool_not_a_result',
        'construction': 'C1@400 G=3 current-policy audit; keep binary_mixed or all_wrong; preserve original pool order',
        'source_pool': {'path': str(pool_path), 'n': 1410, 'sha256': sha256(pool_path)},
        'signal_audit': {'path': str(audit_path), 'n': 1410, 'sha256': sha256(audit_path)},
        'kept': {'binary_mixed': 556, 'all_wrong': 75, 'total': 631},
        'removed': {'all_correct': 779},
        'template_counts': dict(sorted(collections.Counter(r['template'] for r in rows).items())),
        'output': {'path': str(output), 'n': 631, 'sha256': sha256(output)},
        'heldout_id_overlap': 0,
        'limitations': [
            'The subset is policy-dependent and selected using current C1 rollouts; it is not a random 631-question control.',
            'All-wrong groups and stochastic mixed groups can still be zero-variance, so DS warnings cannot be guaranteed to reach zero.',
            'No claim of equal generated tokens, equal compute, or superiority over the full 1410 pool is made before paired evaluation.',
        ],
    }
    result_path = repo / 'rl/results/rsi-r1-filter631-pool.json'
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
