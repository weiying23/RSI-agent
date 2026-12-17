#!/usr/bin/env python3
"""verl custom reward adapter for the shared RSI binary grader."""
from rsi.grade import grade_one


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    """Return 1 for a correct answer and 0 for wrong/unparseable answers."""
    del data_source, extra_info  # The frozen grader does not need dataset metadata.
    return float(grade_one(ground_truth, solution_str or '')['correct'])
