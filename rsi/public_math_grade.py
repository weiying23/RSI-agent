"""math_verify grader for public math benchmarks such as MATH-500.

This is separate from the frozen numeric grader used by the internal bank.
It follows ms-swift's MathAccuracy extraction settings without modifying ms-swift.
"""
from __future__ import annotations

from . import config
from .grade import extract_boxed, reasoning_chars

# Five seconds produced a false negative on a valid trigonometric identity in
# MATH-500. Keep this explicit so both public arms are regraded identically.
VERIFY_TIMEOUT_SECONDS = 60


def grade_one(ref_answer: str, response: str) -> dict:
    from latex2sympy2_extended import NormalizationConfig
    from math_verify import LatexExtractionConfig, parse, verify

    boxed, n_boxed = extract_boxed(response)
    flags: dict = {
        'n_boxed': n_boxed,
        'no_boxed': n_boxed == 0,
        'multi_boxed': n_boxed > 1,
        'resp_chars': len(response),
        'reasoning_chars': reasoning_chars(response),
        'no_reasoning_direct': reasoning_chars(response) < config.MIN_REASONING_CHARS,
        'gold_parse_fail': False,
        'verify_timeout_seconds': VERIFY_TIMEOUT_SECONDS,
    }
    extraction_config = [LatexExtractionConfig(
        normalization_config=NormalizationConfig(
            nits=False,
            malformed_operators=False,
            basic_latex=True,
            boxed=True,
            units=True,
        ),
        boxed_match_priority=0,
        try_extract_without_anchor=False,
    )]
    try:
        # MATH-500's answer field is a bare expression. Wrap it so extraction
        # cannot mistake the first number inside a tuple/radical for the gold.
        gold = parse(f'\\boxed{{{ref_answer}}}', extraction_config=extraction_config,
                     extraction_mode='first_match')
    except Exception:
        gold = []
    flags['gold_parse_fail'] = not gold
    try:
        predicted = parse(
            response,
            extraction_config=extraction_config,
            extraction_mode='first_match',
        )
    except Exception:
        predicted = []
    flags['parse_fail'] = not predicted
    try:
        correct = bool(gold and predicted and verify(
            gold, predicted, timeout_seconds=VERIFY_TIMEOUT_SECONDS))
    except Exception:
        correct = False
    return {
        'correct': correct,
        'flags': flags,
        'extracted': '; '.join(str(x) for x in predicted) if predicted else boxed,
    }
