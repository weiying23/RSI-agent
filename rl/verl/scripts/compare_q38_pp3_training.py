#!/usr/bin/env python3
"""Descriptive matched-step diagnostics for ms-swift and verl PP3 GRPO logs.

The output contains aggregates only. Equal steps are not treated as equal token
compute, and per-step trajectories are not presented as independent samples.
"""
import argparse
import json
import math
import re
import statistics
from pathlib import Path

ANSI = re.compile(r"\x1b\[[0-9;]*m")
STEP = re.compile(r"(?:^|\s)step:(\d+) - (.*)$")
NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
FIELD = re.compile(rf"([A-Za-z0-9_/]+):({NUMBER})(?=\s|$)")
METRICS = {
    "reward": ("reward", "critic/score/mean"),
    "loss": ("loss", "actor/loss"),
    "grad_norm": ("grad_norm", "actor/grad_norm"),
    "learning_rate": ("learning_rate", "actor/lr"),
    "response_length_mean": ("completions/mean_length", "response_length/mean"),
    "zero_std_fraction": ("frac_reward_zero_std", None),
    "filtered_groups": (None, "training/filter_groups/evicted_samples"),
    "step_seconds": ("train_speed(s/it)", "timing_s/step"),
}


def read_msswift(path):
    rows = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "iteration" not in row:
            continue
        step = int(str(row["iteration"]).split("/", 1)[0])
        rows[step] = row
    return rows


def read_verl(path):
    rows = {}
    for raw in path.read_text(errors="replace").splitlines():
        match = STEP.search(ANSI.sub("", raw))
        if not match:
            continue
        step = int(match.group(1))
        rows[step] = {key: float(value) for key, value in FIELD.findall(match.group(2))}
    return rows


def finite(values):
    return [value for value in values if math.isfinite(value)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--msswift-logging", type=Path, required=True)
    parser.add_argument("--verl-console", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    ms = read_msswift(args.msswift_logging)
    verl = read_verl(args.verl_console)
    common = sorted(ms.keys() & verl.keys())
    if not common:
        raise RuntimeError("No common training steps found")

    result = {
        "scope": "Descriptive same-step backend diagnostics; not independent significance samples",
        "steps": {
            "msswift": len(ms),
            "verl": len(verl),
            "common": len(common),
            "first_common": common[0],
            "last_common": common[-1],
        },
        "metrics": {},
        "response_token_accounting": {},
        "claim_limits": [
            "Dynamic sampling makes equal steps unequal generated tokens and compute.",
            "Different backend kernels and RNG streams do not require bit-identical trajectories.",
            "Single-seed training diagnostics do not establish an independent RSI advantage.",
        ],
    }
    for label, (ms_key, verl_key) in METRICS.items():
        entry = {}
        for arm, rows, key in (("msswift", ms, ms_key), ("verl", verl, verl_key)):
            if key is None:
                continue
            values = finite(rows[step][key] for step in common if key in rows[step])
            if not values:
                continue
            entry[arm] = {
                "key": key,
                "n": len(values),
                "mean": statistics.fmean(values),
                "last": values[-1],
                "last_100_mean": statistics.fmean(values[-100:]),
            }
        if "msswift" in entry and "verl" in entry:
            entry["verl_minus_msswift_mean"] = entry["verl"]["mean"] - entry["msswift"]["mean"]
        if entry:
            result["metrics"][label] = entry

    token_sums = {}
    for arm, rows, key in (
        ("msswift", ms, "completions/mean_length"),
        ("verl", verl, "response_length/mean"),
    ):
        values = finite(rows[step][key] for step in common if key in rows[step])
        if values:
            token_sums[arm] = {
                "accepted_responses_per_step": 3,
                "estimated_accepted_response_tokens": 3 * sum(values),
                "mean_tokens_per_response": statistics.fmean(values),
            }
    result["response_token_accounting"] = token_sums
    if len(token_sums) == 2:
        result["response_token_accounting"]["verl_over_msswift"] = (
            token_sums["verl"]["estimated_accepted_response_tokens"]
            / token_sums["msswift"]["estimated_accepted_response_tokens"]
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
