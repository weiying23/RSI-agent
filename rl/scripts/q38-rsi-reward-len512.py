#!/usr/bin/env python3
"""Binary correctness with a mild correct-response length decay after 512 tokens.

Exploratory R1-LenCtrl reward. Correct responses retain reward >=0.5 through the
768-token cap; wrong/unparseable responses remain zero. Because length variation
can create nonzero reward variance in all-correct groups, DS warning reduction is
not evidence of reduced curriculum saturation for this arm.
"""
import os
from typing import List

from transformers import AutoTokenizer
from rsi.grade import grade_one
from swift.rewards import ORM, orms
from swift.utils import get_logger

logger = get_logger()
TOKENIZER_PATH = os.getenv('REWARD_TOKENIZER_PATH', '/workspace/learning/models/Qwen2.5-3B-Instruct')
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH, trust_remote_code=True)


def length_adjusted_reward(correct, n_tokens):
    if not correct:
        return 0.0
    if n_tokens <= 512:
        return 1.0
    fraction = min(1.0, (n_tokens - 512) / (768 - 512))
    return 1.0 - 0.5 * fraction


class RSIGradeLengthORM(ORM):
    def __init__(self, args=None, **kwargs):
        super().__init__(args=args, **kwargs)
        self.rank = int(os.getenv('RANK', '-1'))
        self.total = 0
        self.penalized = 0

    def __call__(self, completions: List[str], solution: List[str], **kwargs) -> List[float]:
        if len(completions) != len(solution):
            raise ValueError(f'completions/solution mismatch: {len(completions)} != {len(solution)}')
        rewards = []
        batch_penalized = 0
        for answer_frac, response in zip(solution, completions):
            result = grade_one(answer_frac, response)
            n_tokens = len(tokenizer(response or '')['input_ids'])
            reward = length_adjusted_reward(bool(result['correct']), n_tokens)
            batch_penalized += int(bool(result['correct']) and reward < 1.0)
            rewards.append(reward)
        self.total += len(rewards)
        self.penalized += batch_penalized
        state = kwargs.get('trainer_state')
        step = getattr(state, 'global_step', -1)
        logger.info(f'[rsi_len512] rank={self.rank} step={step} '
                    f'batch_length_penalized={batch_penalized}/{len(rewards)} '
                    f'rank_cumulative_length_penalized={self.penalized}/{self.total}')
        return rewards


orms['rsi_len512'] = RSIGradeLengthORM
