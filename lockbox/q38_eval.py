#!/usr/bin/env python3
"""Qwen3.8/vLLM evaluation wrapper for the frozen RSI-agent protocol.

The harness is frozen for weight-only comparisons: H0 instruction, no shots,
no format retry and no self-consistency. Replicates use fixed, paired seeds.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
LEARNING = REPO.parent
sys.path.insert(0, str(REPO))
from rsi import grade  # noqa: E402
from rsi.genome import H0  # noqa: E402
from rsi.public_math_grade import grade_one as math_grade_one  # noqa: E402


def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def write_jsonl(path, rows):
    Path(path).write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=['train', 'probe', 'promo', 'promo90', 'heldout'], default=None)
    ap.add_argument('--input', type=Path, default=None,
                    help='自定义题集 jsonl（行含 messages/solution/id/template），优先于 --split；判分与生成协议不变')
    ap.add_argument('--grader', choices=['numeric', 'math_verify'], default='numeric',
                    help='numeric为内部题库冻结判分器；MATH-500等公共符号数学题显式选math_verify')
    ap.add_argument('--adapter', default='')
    ap.add_argument('--model', default='/opt/models/Qwen3.8-27B-FP8')
    ap.add_argument('--model_type', default='qwen3_5')
    ap.add_argument('--template', default='qwen3_8')
    ap.add_argument('--output_dir', type=Path, required=True)
    ap.add_argument('--reps', type=int, default=1)
    ap.add_argument('--temperature', type=float, default=0.7)
    ap.add_argument('--top_p', type=float, default=0.9)
    ap.add_argument('--max_new_tokens', type=int, default=384)
    ap.add_argument('--max_length', type=int, default=768)
    ap.add_argument('--vllm_max_model_len', type=int, default=1024)
    ap.add_argument('--vllm_engine_kwargs', default=None,
                    help='可选vLLM EngineArgs JSON，仅用于节点特定的兼容后端；默认不改变冻结协议')
    ap.add_argument('--enable_thinking', choices=['true', 'false'], default=None)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.input:
        rows = read_jsonl(args.input)
    elif args.split == 'heldout':
        source = REPO / 'lockbox/heldout_v1.jsonl'
        actual = hashlib.sha256(source.read_bytes()).hexdigest()
        expected = (REPO / 'lockbox/heldout_v1.sha256').read_text().split()[0]
        assert actual == expected, 'held-out SHA256 mismatch'
        problems = read_jsonl(source)
        rows = [{'messages': [{'role': 'system', 'content': H0().instruction},
                              {'role': 'user', 'content': p['question']}],
                 'solution': p['answer_frac'], 'id': p['id'], 'template': p['template']}
                for p in problems]
    else:
        if args.split is None:
            ap.error('必须提供 --split 或 --input')
        name = 'train-hard' if args.split == 'train' else args.split
        rows = read_jsonl(LEARNING / f'rsi-q38/{name}.jsonl')
    input_path = args.output_dir / 'input.jsonl'
    write_jsonl(input_path, rows)

    harness = {'instruction': H0().instruction, 'k_shots': 0, 'format_retry': 0,
               'self_consistency_k': 1, 'temperature': args.temperature, 'top_p': args.top_p,
               'max_new_tokens': args.max_new_tokens,
               'enable_thinking': None if args.enable_thinking is None else args.enable_thinking == 'true'}
    (args.output_dir / 'harness.json').write_text(json.dumps(harness, ensure_ascii=False, indent=2) + '\n')
    all_grades = []
    for rep in range(args.reps):
        raw_path = args.output_dir / f'raw-r{rep}.jsonl'
        if raw_path.exists():
            raw = read_jsonl(raw_path)
            if len(raw) != len(rows):
                raise RuntimeError(f'partial/existing result refused: {raw_path} ({len(raw)}/{len(rows)})')
        else:
            log_path = args.output_dir / f'infer-r{rep}.log'
            cmd = [
                sys.executable, str(LEARNING / 'ms-swift-main/swift/cli/infer.py'),
                '--model', args.model, '--model_type', args.model_type,
                '--template', args.template, '--load_args', 'true', '--infer_backend', 'vllm',
                '--val_dataset', str(input_path), '--val_dataset_shuffle', 'false',
                '--strict', 'true', '--remove_unused_columns', 'false',
                '--temperature', str(args.temperature), '--top_p', str(args.top_p),
                '--max_new_tokens', str(args.max_new_tokens), '--stream', 'false',
                '--seed', str(20261205 + rep), '--data_seed', str(20261205 + rep),
                '--vllm_tensor_parallel_size', '1', '--vllm_gpu_memory_utilization', '0.30',
                '--vllm_max_num_seqs', '4', '--vllm_max_model_len', str(args.vllm_max_model_len),
                '--vllm_enforce_eager', 'true', '--vllm_enable_prefix_caching', 'false',
                '--vllm_max_lora_rank', '8', '--max_length', str(args.max_length), '--truncation_strategy', 'left',
                '--write_batch_size', '1000', '--result_path', str(raw_path),
            ]
            if args.adapter:
                cmd += ['--adapters', args.adapter]
            if args.vllm_engine_kwargs:
                cmd += ['--vllm_engine_kwargs', args.vllm_engine_kwargs]
            if args.enable_thinking is not None:
                cmd += ['--enable_thinking', args.enable_thinking]
            env = dict(os.environ, TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1')
            with log_path.open('w') as log:
                proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
            if proc.returncode:
                raise RuntimeError(f'infer failed ({proc.returncode}); see {log_path}')
            raw = read_jsonl(raw_path)
        assert len(raw) == len(rows), (len(raw), len(rows))
        rep_grades = []
        for i, (gold, out) in enumerate(zip(rows, raw)):
            assert out['messages'][:-1] == gold['messages'], f'row mismatch {i}'
            result = (grade.grade_one if args.grader == 'numeric' else math_grade_one)(
                str(gold['solution']), out['response'])
            rep_grades.append({'id': gold.get('id', str(i)), 'rep': rep,
                               'correct': result['correct'], 'extracted': result['extracted'],
                               'flags': result['flags']})
        write_jsonl(args.output_dir / f'grades-r{rep}.jsonl', rep_grades)
        all_grades.append(rep_grades)
        print(f"rep={rep} {json.dumps(grade.summarize(rep_grades), ensure_ascii=False)}", flush=True)

    per_problem = []
    for i, row in enumerate(rows):
        values = [int(all_grades[r][i]['correct']) for r in range(args.reps)]
        per_problem.append({'id': row.get('id', str(i)), 'correct_by_rep': values,
                            'mean_accuracy': sum(values) / len(values)})
    write_jsonl(args.output_dir / 'per_problem.jsonl', per_problem)
    flat = [x for rep_grades in all_grades for x in rep_grades]
    summary = {'split': args.split or f'custom:{args.input.name}', 'n': len(rows), 'reps': args.reps,
               'accuracy_avg_at_reps': sum(x['mean_accuracy'] for x in per_problem) / len(rows),
               'attempt_metrics': grade.summarize(flat),
               'adapter': args.adapter or None, 'model': args.model, 'grader': args.grader,
               'model_type': args.model_type, 'template': args.template, 'harness': harness,
               'vllm_engine_kwargs': args.vllm_engine_kwargs,
               'raw_files': [f'raw-r{r}.jsonl' for r in range(args.reps)]}
    (args.output_dir / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
