#!/usr/bin/env python3
"""Probe the exact vLLM server memory settings used by the Qwen3.8 PP3 smoke."""
import json
import threading
import time
from pathlib import Path

MEMORY_LOG = Path("/workspace/learning/logs/verl/q38-27b-vllm-exact-server-flags-probe-memory.jsonl")


def used_bytes():
    fields = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        fields[key] = int(value.strip().split()[0]) * 1024
    return fields["MemTotal"] - fields["MemAvailable"]


def main():
    stop = threading.Event()
    peak = 0

    def monitor():
        nonlocal peak
        with MEMORY_LOG.open("w") as output:
            while not stop.is_set():
                used = used_bytes()
                peak = max(peak, used)
                output.write(json.dumps({"time": time.time(), "used_gib": used / 2**30}) + "\n")
                output.flush()
                stop.wait(0.5)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    try:
        from vllm import LLM

        llm = LLM(
            model="/opt/models/Qwen3.8-27B-FP8",
            tokenizer="/opt/models/Qwen3.8-27B-FP8",
            dtype="bfloat16",
            load_format="auto",
            distributed_executor_backend="mp",
            worker_extension_cls="verl.workers.rollout.vllm.utils.vllm_utils.vLLMColocateWorkerExtension",
            max_model_len=1024,
            max_num_seqs=3,
            enable_chunked_prefill=True,
            max_num_batched_tokens=1024,
            enable_prefix_caching=False,
            enable_sleep_mode=True,
            logprobs_mode="processed_logprobs",
            enforce_eager=True,
            gpu_memory_utilization=0.30,
            disable_log_stats=True,
            tensor_parallel_size=1,
            seed=42,
            enable_lora=True,
            max_loras=1,
            max_cpu_loras=1,
            max_lora_rank=8,
            enable_tower_connector_lora=True,
        )
        print("EXACT_SERVER_FLAGS_MODEL_INIT_OK", flush=True)
        llm.sleep(level=1)
        print("EXACT_SERVER_FLAGS_SLEEP_OK", flush=True)
        llm.wake_up()
        print("EXACT_SERVER_FLAGS_WAKE_OK", flush=True)
    finally:
        stop.set()
        thread.join(timeout=2)
        print("HOST_MEMORY_PEAK_GIB", peak / 2**30, flush=True)


if __name__ == "__main__":
    main()
