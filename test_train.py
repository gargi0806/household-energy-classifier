import unittest
from train import synthetic_readings, train
class ClassifierTests(unittest.TestCase):
    def test_data(self):
        x, y = synthetic_readings()
        self.assertEqual(len(x), len(y))
        self.assertEqual(set(y), {"low", "medium", "high"})
        self.assertFalse(x.isna().any().any())
    def test_evaluation(self):
        result, _ = train()
        self.assertEqual(sum(map(sum, result["confusion_matrix"])), result["test_rows"])
        self.assertGreater(result["accuracy"], 0.35)
        self.assertLessEqual(result["accuracy"], 1)
