#!/usr/bin/env python3
"""Recover the exact post-dynamic-sampling GRPO prompt sequence from completion logs.

The saved completions contain the accepted group after dynamic sampling, with three
identically prompted rollouts per training step. Exact full-prompt matching maps each
accepted group back to its original row in the immutable 1410-question pool.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, 'w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


def render_prompt(row):
    messages = row['messages']
    system = [m['content'] for m in messages if m['role'] == 'system']
    user = [m['content'] for m in messages if m['role'] == 'user']
    assert len(system) == 1 and len(user) == 1
    return (f'<|im_start|>system\n{system[0]}<|im_end|>\n'
            f'<|im_start|>user\n{user[0]}<|im_end|>\n<|im_start|>assistant\n')


def recover(arm, raw_dir, pool, prompt_to_index):
    raw_path = raw_dir / 'completions.jsonl'
    records = read_jsonl(raw_path)
    assert len(records) == 500, (arm, len(records))
    reward_key = next(k for k in records[0] if k not in {'gen_step', 'prompt', 'completion', 'advantages'})
    accepted_rows = []
    audit_rows = []
    for raw_index, record in enumerate(records):
        steps = record['gen_step']
        prompts = record['prompt']
        completions = record['completion']
        rewards = record[reward_key]
        advantages = record['advantages']
        assert len(steps) == len(prompts) == len(completions) == len(rewards) == len(advantages) == 3
        assert len(set(steps)) == 1 and steps[0] == raw_index, (arm, raw_index, steps)
        assert len(set(prompts)) == 1, (arm, raw_index, 'non-identical group prompts')
        assert prompts[0] in prompt_to_index, (arm, raw_index, 'prompt not in original pool')
        pool_index = prompt_to_index[prompts[0]]
        row = pool[pool_index]
        accepted_rows.append(row)
        audit_rows.append({
            'step': steps[0],
            'raw_record_index': raw_index,
            'pool_index': pool_index,
            'id': row['id'],
            'template': row['template'],
            'difficulty': row['difficulty'],
            'reward_function': reward_key,
            'rewards': rewards,
            'advantages': advantages,
        })

    unique_rows = list({row['id']: row for row in accepted_rows}.values())
    assert len({row['id'] for row in pool}) == len(pool) == 1410
    write_jsonl(raw_dir / 'accepted-steps.jsonl', audit_rows)
    write_jsonl(raw_dir / 'replay500.jsonl', accepted_rows)
    write_jsonl(raw_dir / 'replay400.jsonl', accepted_rows[:400])
    write_jsonl(raw_dir / 'unique.jsonl', unique_rows)
    id_counts = collections.Counter(row['id'] for row in accepted_rows)
    summary = {
        'arm': arm,
        'recovery_method': 'exact full rendered-prompt match to train-pool-v2.jsonl',
        'source_completions': str(raw_path),
        'source_completions_sha256': sha256(raw_path),
        'n_training_steps': len(records),
        'n_accepted_groups': len(accepted_rows),
        'n_completions': sum(len(r['completion']) for r in records),
        'n_unique_question_ids': len(unique_rows),
        'n_duplicate_accepted_groups': len(accepted_rows) - len(unique_rows),
        'n_unmatched_prompts': 0,
        'n_zero_reward_variance_accepted_groups': sum(len(set(r[reward_key])) == 1 for r in records),
        'accepted_template_counts': dict(sorted(collections.Counter(r['template'] for r in accepted_rows).items())),
        'unique_template_counts': dict(sorted(collections.Counter(r['template'] for r in unique_rows).items())),
        'duplicate_question_counts': {k: v for k, v in sorted(id_counts.items()) if v > 1},
        'outputs': {
            'accepted_steps': str(raw_dir / 'accepted-steps.jsonl'),
            'replay500': str(raw_dir / 'replay500.jsonl'),
            'replay400': str(raw_dir / 'replay400.jsonl'),
            'unique': str(raw_dir / 'unique.jsonl'),
        },
        'replay500_sha256': sha256(raw_dir / 'replay500.jsonl'),
        'replay400_sha256': sha256(raw_dir / 'replay400.jsonl'),
        'unique_sha256': sha256(raw_dir / 'unique.jsonl'),
    }
    with open(raw_dir / 'summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write('\n')
    return accepted_rows, summary


def main():
    parser = argparse.ArgumentParser()
    default_root = Path(__file__).resolve().parents[3]
    parser.add_argument('--learning-root', type=Path, default=default_root)
    args = parser.parse_args()
    root = args.learning_root
    pool_path = root / 'rsi-q38/train-pool-v2.jsonl'
    raw_root = root / 'RSI-agent/rl/results/recovered-training-logs'
    pool = read_jsonl(pool_path)
    prompt_to_index = {render_prompt(row): i for i, row in enumerate(pool)}
    assert len(prompt_to_index) == len(pool) == 1410
    outputs = {}
    summaries = {}
    for arm in ('v2', 'C1', 'C2'):
        outputs[arm], summaries[arm] = recover(arm, raw_root / arm, pool, prompt_to_index)
    ids = {arm: [row['id'] for row in rows] for arm, rows in outputs.items()}
    sets = {arm: set(values) for arm, values in ids.items()}

    def pair(a, b):
        return {
            'shared_unique_questions': len(sets[a] & sets[b]),
            f'{a}_only_unique_questions': len(sets[a] - sets[b]),
            f'{b}_only_unique_questions': len(sets[b] - sets[a]),
            'unique_jaccard': len(sets[a] & sets[b]) / len(sets[a] | sets[b]),
            'same_question_at_same_step': sum(x == y for x, y in zip(ids[a], ids[b])),
        }

    union = set().union(*sets.values())
    comparison = {
        'pool': str(pool_path),
        'pool_sha256': sha256(pool_path),
        'recovery_exact': True,
        'arms': summaries,
        'v2_C1_shared_unique_questions': len(sets['v2'] & sets['C1']),
        'v2_only_unique_questions': len(sets['v2'] - sets['C1']),
        'C1_only_unique_questions': len(sets['C1'] - sets['v2']),
        'v2_C1_unique_jaccard': len(sets['v2'] & sets['C1']) / len(sets['v2'] | sets['C1']),
        'same_question_at_same_step': sum(a == b for a, b in zip(ids['v2'], ids['C1'])),
        'pairwise': {f'{a}_{b}': pair(a, b) for a, b in (('v2', 'C1'), ('v2', 'C2'), ('C1', 'C2'))},
        'shared_by_all_three_unique_questions': len(set.intersection(*sets.values())),
        'accepted_by_any_arm_unique_questions': len(union),
        'never_accepted_by_any_arm_unique_questions': len(pool) - len(union),
        'note': ('These are the actual post-dynamic-sampling accepted groups, not a guessed first-500 subset. '
                 'replay500.jsonl preserves the original step order and duplicate exposures; unique.jsonl deduplicates by ID '
                 'while preserving first occurrence. Never-accepted means absent from accepted update groups; rejected rollout '
                 'candidates were not logged and therefore total generation exposure cannot be reconstructed.'),
    }
    with open(raw_root / 'comparison.json', 'w', encoding='utf-8') as f:
        json.dump(comparison, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print(json.dumps(comparison, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
