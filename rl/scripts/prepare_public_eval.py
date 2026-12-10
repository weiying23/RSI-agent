#!/usr/bin/env python3
"""Convert downloaded GSM8K test and MATH-500 into q38_eval --input format."""
from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    import sys
    learning = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(learning / 'RSI-agent'))
    from rsi.genome import H0

    root = learning / 'rsi-q38/public-eval'
    raw = root / 'raw'
    instruction = H0().instruction
    manifest = {'sources': {}, 'outputs': {}}

    gsm_path = raw / 'gsm8k-test.jsonl'
    gsm_rows = []
    for i, row in enumerate(read_jsonl(gsm_path)):
        answer = row['answer'].rsplit('####', 1)[-1].strip().splitlines()[0]
        answer = answer.replace(',', '').replace('$', '').strip()
        Fraction(answer)  # GSM8K final answers must remain numeric.
        gsm_rows.append({
            'messages': [{'role': 'system', 'content': instruction},
                         {'role': 'user', 'content': row['question']}],
            'solution': answer,
            'id': f'gsm8k-test/{i:04d}',
            'template': 'gsm8k',
        })
    gsm_out = root / 'gsm8k-test.q38.jsonl'
    write_jsonl(gsm_out, gsm_rows)
    manifest['sources']['gsm8k'] = {
        'url': 'https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl',
        'sha256': sha256(gsm_path), 'n': len(gsm_rows), 'grader': 'numeric',
    }
    manifest['outputs']['gsm8k'] = {'path': gsm_out.name, 'sha256': sha256(gsm_out)}

    math_path = raw / 'math500-test.jsonl'
    math_rows = []
    for row in read_jsonl(math_path):
        math_rows.append({
            'messages': [{'role': 'system', 'content': instruction},
                         {'role': 'user', 'content': row['problem']}],
            'solution': row['answer'],
            'id': row['unique_id'],
            'template': f"math500/{row['subject']}/level_{row['level']}",
        })
    math_out = root / 'math500-test.q38.jsonl'
    write_jsonl(math_out, math_rows)
    manifest['sources']['math500'] = {
        'url': 'https://hf-mirror.com/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl',
        'sha256': sha256(math_path), 'n': len(math_rows), 'grader': 'math_verify',
    }
    manifest['outputs']['math500'] = {'path': math_out.name, 'sha256': sha256(math_out)}
    (root / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
