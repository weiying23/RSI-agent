#!/usr/bin/env python3
"""Smoke native FP8 Qwen3.5 plus an existing BF16 LoRA and sleep/wake."""
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

MODEL = '/opt/models/Qwen3.8-27B-FP8'
ADAPTER = '/workspace/learning/output/q38-mg-sft-20261204-054307/v0-20261204-134317/checkpoint-1'


def digest(text):
    return {'sha256': hashlib.sha256(text.encode()).hexdigest(), 'chars': len(text)}


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    prompt = tokenizer.apply_chat_template(
        [{'role': 'user', 'content': '计算 1/2 + 1/3，并将最终答案写入 \\boxed{}。'}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    llm = LLM(
        model=MODEL,
        tokenizer=MODEL,
        dtype='bfloat16',
        enable_lora=True,
        max_lora_rank=8,
        max_loras=1,
        max_cpu_loras=1,
        gpu_memory_utilization=0.40,
        max_model_len=1024,
        enforce_eager=True,
        enable_sleep_mode=True,
        seed=42,
    )
    sampling = SamplingParams(temperature=0, max_tokens=32, seed=42)
    adapter = LoRARequest('q38-shared-sft', 1, ADAPTER)
    base = llm.generate([prompt], sampling)[0].outputs[0].text
    trained = llm.generate([prompt], sampling, lora_request=adapter)[0].outputs[0].text
    assert trained.strip(), 'empty adapter generation'
    llm.sleep(level=1)
    llm.wake_up()
    restored = llm.generate([prompt], sampling, lora_request=adapter)[0].outputs[0].text
    result = {
        'status': 'passed',
        'base': digest(base),
        'adapter': digest(trained),
        'adapter_after_sleep_wake': digest(restored),
        'base_adapter_text_equal': base == trained,
        'adapter_sleep_wake_text_equal': trained == restored,
        'adapter_path': ADAPTER,
    }
    assert trained == restored, result
    output = Path('/workspace/learning/logs/verl/qwen35-vllm-fp8-lora-smoke-result.json')
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
