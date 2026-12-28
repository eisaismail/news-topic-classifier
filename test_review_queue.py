from unittest import TestCase

from review_queue import summarize, summarize_by_topic


class ReviewTests(TestCase):
    def test_ties_and_budget(self):
        rows = [{"row_id": i, "label": 0, "m_prediction": int(i == 1), "m_score": .5}
                for i in (2, 1, 3, 4)]
        self.assertEqual(summarize(rows, "m", 25), (1, 1, .25, 0))
        self.assertEqual(summarize(rows, "m", 0), (0, 0, 0, .25))
        with self.assertRaises(ValueError):
            summarize(rows * 2, "m", 25)
        with self.assertRaises(ValueError):
            summarize(rows, "m", 100)

    def test_topic_breakdown_uses_one_global_queue_and_true_labels(self):
        rows = [
            {"row_id": 3, "label": 0, "m_prediction": 2, "m_score": .3},
            {"row_id": 1, "label": 2, "m_prediction": 0, "m_score": .1},
            {"row_id": 2, "label": 2, "m_prediction": 2, "m_score": .2},
            {"row_id": 4, "label": 0, "m_prediction": 0, "m_score": .9},
        ]
        topics = summarize_by_topic(rows, "m", 50)
        self.assertEqual(topics, {
            "World": (0, 0, 2, 1),
            "Sports": (0, 0, 0, 0),
            "Business": (2, 1, 0, 0),
            "Science and Technology": (0, 0, 0, 0),
        })
        reviewed, routed, automatic, missed = map(sum, zip(*topics.values(), strict=True))
        self.assertEqual(summarize(rows, "m", 50),
                         (reviewed, routed, (routed + missed) * reviewed / len(rows),
                          missed / automatic))
