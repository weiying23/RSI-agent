#!/usr/bin/env python3
"""ms-swift ORM adapter: directly reuse RSI-agent's single grade implementation."""
import os
from typing import List

from rsi.grade import grade_one
from swift.rewards import ORM, orms
from swift.utils import get_logger

logger = get_logger()


class RSIGradeORM(ORM):
    def __init__(self, args=None, **kwargs):
        super().__init__(args=args, **kwargs)
        self.rank = int(os.getenv('RANK', '-1'))
        self.total = 0
        self.parse_fail = 0

    def __call__(self, completions: List[str], solution: List[str], **kwargs) -> List[float]:
        if len(completions) != len(solution):
            raise ValueError(f'completions/solution mismatch: {len(completions)} != {len(solution)}')
        rewards = []
        batch_parse_fail = 0
        for answer_frac, response in zip(solution, completions):
            result = grade_one(answer_frac, response)
            batch_parse_fail += int(result['flags']['parse_fail'])
            rewards.append(float(result['correct']))
        self.total += len(rewards)
        self.parse_fail += batch_parse_fail
        state = kwargs.get('trainer_state')
        step = getattr(state, 'global_step', -1)
        logger.info(f'[rsi_grade] rank={self.rank} step={step} '
                    f'batch_parse_fail={batch_parse_fail}/{len(rewards)} '
                    f'rank_cumulative_parse_fail={self.parse_fail}/{self.total}')
        return rewards


orms['rsi_grade'] = RSIGradeORM
