#!/usr/bin/env python3
"""ms-swift ORM adapter v2: 多分量奖励（正确性主导 + 数学部分分 + 微小格式分）。

设计依据：
- Bauer et al. 2026（低数据RLVR）：多分量奖励让全错组内部也产生梯度信号。
- 本仓库3B实验的教训：二元0/1奖励下，组内方差几乎全部来自"写不写boxed"的
  格式抖动，GRPO学到的只有交卷规范（数学净贡献-0.74pp）。

分量设计（正确性权重5:1绝对主导，防止格式再次劫持梯度）：
- 1.00  boxed答案判分正确
- 0.20  gold数值以独立数值形式出现在回答中（算出过正确值但未正确finalize；
         对应反事实分析中"末尾已算对但没装boxed"的那76%）
- 0.05  单boxed可解析但数值错误（维持格式合规的微弱信号）
- 0.00  parse fail 且 gold 未出现
"""
import os
import re
from fractions import Fraction
from typing import List

from rsi.grade import grade_one
from swift.rewards import ORM, orms
from swift.utils import get_logger

logger = get_logger()


def _gold_forms(answer_frac: str) -> List[str]:
    """gold的等价数值表示：整数/最简分数/有限小数。返回正则转义后的模式。"""
    forms = set()
    s = str(answer_frac).strip()
    forms.add(s)
    try:
        f = Fraction(s)
        if f.denominator == 1:
            forms.add(str(f.numerator))
        else:
            forms.add(f"{f.numerator}/{f.denominator}")
            if f.limit_denominator(10**9) == f:
                t = f"{float(f):.10f}".rstrip('0').rstrip('.')
                if t:
                    forms.add(t)
    except (ValueError, ZeroDivisionError):
        pass
    return [re.escape(x) for x in forms if x]


def _gold_appears(answer_frac: str, response: str) -> bool:
    """gold以独立数值出现：前后不是数字/小数点/斜杠。

    例：gold=917 时能匹配"答案是917"但不能匹配"9170"或"91/7"；
    gold=3/4 时匹配"3/4"或"0.75"，不能匹配"23/45"。
    """
    forms = _gold_forms(answer_frac)
    if not forms or not response:
        return False
    pattern = r"(?<![\d./])(?:" + "|".join(forms) + r")(?![\d./])"
    return re.search(pattern, response) is not None


class RSIGradeV2ORM(ORM):
    def __init__(self, args=None, **kwargs):
        super().__init__(args=args, **kwargs)
        self.rank = int(os.getenv('RANK', '-1'))
        self.total = 0
        self.n_correct = 0
        self.n_partial = 0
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
            elif _gold_appears(answer_frac, response):
                r = 0.2
                self.n_partial += 1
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
        logger.info(f'[rsi_grade_v2] rank={self.rank} step={step} batch_n={len(rewards)} '
                    f'cum correct={self.n_correct} partial={self.n_partial} '
                    f'fmt={self.n_fmt} zero={self.n_zero} total={self.total}')
        return rewards


orms['rsi_grade_v2'] = RSIGradeV2ORM
