import unittest

from rl.scripts.audit_math_improvement import gold_found


class GoldFoundNumericBoundaryTest(unittest.TestCase):
    def test_decimal_and_fraction_interiors_do_not_match(self):
        cases = [
            ('1', '1.5'),
            ('1', '1/2'),
            ('1/2', '11/20'),
            ('2', 'x=2.5'),
            ('2', '12'),
        ]
        for solution, response in cases:
            with self.subTest(solution=solution, response=response):
                self.assertFalse(gold_found(solution, response))

    def test_complete_numeric_forms_still_match(self):
        cases = [
            ('1', '答案是 1。'),
            ('1/2', '答案是 1/2。'),
            ('1/2', r'答案是 \frac{1}{2}。'),
            ('2', 'x=2.0'),
        ]
        for solution, response in cases:
            with self.subTest(solution=solution, response=response):
                self.assertTrue(gold_found(solution, response))


if __name__ == '__main__':
    unittest.main()
