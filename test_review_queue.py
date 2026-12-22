from unittest import TestCase
from review_queue import summarize


class ReviewTests(TestCase):
    def test_ties_and_budget(self):
        rows = [dict(row_id=i, label=0, m_prediction=int(i == 1), m_score=.5)
                for i in (2, 1, 3, 4)]
        self.assertEqual(summarize(rows, "m", 25), (1, 1, .25, 0))
        self.assertEqual(summarize(rows, "m", 0), (0, 0, 0, .25))
        with self.assertRaises(ValueError):
            summarize(rows * 2, "m", 25)
        with self.assertRaises(ValueError):
            summarize(rows, "m", 100)
