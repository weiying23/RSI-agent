import unittest

from rl.verl.rewards.q38_reward import compute_score


class Q38VerlRewardTest(unittest.TestCase):
    def test_shared_binary_grader(self):
        self.assertEqual(compute_score('q38', r'答案是\\boxed{1/2}', '1/2'), 1.0)
        self.assertEqual(compute_score('q38', r'答案是\\boxed{1/3}', '1/2'), 0.0)
        self.assertEqual(compute_score('q38', '没有最终答案', '1/2'), 0.0)


if __name__ == '__main__':
    unittest.main()
