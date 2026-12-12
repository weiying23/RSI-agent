#!/usr/bin/env python3
"""Compatibility entry point for the canonical lockbox/q38_eval.py harness.

Keep this wrapper so existing rl/scripts invocations continue to work without
maintaining a second, diverging copy of generation and grading logic.
"""
from pathlib import Path
import runpy


if __name__ == '__main__':
    canonical = Path(__file__).resolve().parents[2] / 'lockbox' / 'q38_eval.py'
    runpy.run_path(str(canonical), run_name='__main__')
