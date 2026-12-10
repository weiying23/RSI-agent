#!/usr/bin/env python3
"""ms-swift ORM adapter 消融C2：正确1.0 + 可解析错误0.05，**无0.2 gold部分分**。

用途：与v2（C3）配对，隔离0.2 gold出现部分分的增量贡献。
与v2的唯一差异：删除 _gold_appears 分支。
"""
import os
from typing import List

from rsi.grade import grade_one
from swift.rewards import ORM, orms
from swift.utils import get_logger

logger = get_logger()


class RSIGradeC2ORM(ORM):
    def __init__(self, args=None, **kwargs):
        super().__init__(args=args, **kwargs)
        self.rank = int(os.getenv('RANK', '-1'))
        self.total = 0
        self.n_correct = 0
        self.n_fmt = 0
        self.n_zero = 0

    def __call__(self, completions: List[str], solution: List[str], **kwargs) -> List[float]:
        if len(completions) != len(solution):
            raise ValueError(f'completions/solution mismatch: {len(completions)} != {len(solution)}')
        rewards = []
        for answer_frac, response in zip(solution, completions):
            result = grade_one(answer_frac, response)
            if result['correct']:
                r = 1.0
                self.n_correct += 1
            elif not result['flags']['parse_fail']:
                r = 0.05
                self.n_fmt += 1
            else:
                r = 0.0
                self.n_zero += 1
            rewards.append(r)
        self.total += len(rewards)
        state = kwargs.get('trainer_state')
        step = getattr(state, 'global_step', -1)
        logger.info(f'[rsi_grade_c2] rank={self.rank} step={step} batch_n={len(rewards)} '
                    f'cum correct={self.n_correct} fmt={self.n_fmt} '
                    f'zero={self.n_zero} total={self.total}')
        return rewards


orms['rsi_grade_c2'] = RSIGradeC2ORM
