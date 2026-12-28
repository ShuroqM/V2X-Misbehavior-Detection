
import sys
import unittest
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parents[1] / "src"

sys.path.insert(0, str(SRC))

from attribution_v2 import evaluate
from development_loader import load_config


class TestAttribution(unittest.TestCase):

    def evaluate_case(self, actual, predicted):

        truth = {"window_1": set(actual)}

        predictions = {
            "window_1": set(predicted)
        }

        result = evaluate(
            pd.DataFrame(),
            truth,
            predictions,
            "Train",
            "central"
        )

        return result.iloc[0]

    def test_correct_prediction(self):

        row = self.evaluate_case(["A"], ["A"])

        self.assertEqual(row["tp"], 1)
        self.assertEqual(row["fp"], 0)
        self.assertEqual(row["fn"], 0)
        self.assertEqual(row["precision"], 1)
        self.assertEqual(row["recall"], 1)
        self.assertEqual(row["f1"], 1)
        self.assertTrue(row["exact_match"])

    def test_wrong_prediction(self):

        row = self.evaluate_case(["A"], ["B"])

        self.assertEqual(row["tp"], 0)
        self.assertEqual(row["fp"], 1)
        self.assertEqual(row["fn"], 1)
        self.assertEqual(row["f1"], 0)
        self.assertFalse(row["exact_match"])

    def test_multiple_candidates(self):

        row = self.evaluate_case(
            ["A", "B"],
            ["A", "C"]
        )

        self.assertEqual(row["tp"], 1)
        self.assertEqual(row["fp"], 1)
        self.assertEqual(row["fn"], 1)
        self.assertAlmostEqual(row["precision"], 0.5)
        self.assertAlmostEqual(row["recall"], 0.5)
        self.assertAlmostEqual(row["f1"], 0.5)
        self.assertTrue(row["ambiguous"])

    def test_abstention(self):

        row = self.evaluate_case(["A"], [])

        self.assertEqual(row["tp"], 0)
        self.assertEqual(row["fp"], 0)
        self.assertEqual(row["fn"], 1)
        self.assertTrue(row["abstain"])
        self.assertEqual(row["f1"], 0)

    def test_normal_window(self):

        row = self.evaluate_case([], [])

        self.assertFalse(row["attack_window"])
        self.assertTrue(row["exact_match"])
        self.assertEqual(row["fp"], 0)

    def test_false_attribution(self):

        row = self.evaluate_case([], ["A"])

        self.assertFalse(row["attack_window"])
        self.assertEqual(row["fp"], 1)
        self.assertFalse(row["exact_match"])

    def test_partial_recall(self):

        row = self.evaluate_case(
            ["A", "B"],
            ["A"]
        )

        self.assertAlmostEqual(row["precision"], 1)
        self.assertAlmostEqual(row["recall"], 0.5)
        self.assertAlmostEqual(row["f1"], 2 / 3)

    def test_test_isolation(self):

        config = load_config()

        self.assertFalse(config["test_enabled"])

        self.assertNotIn(
            "Test",
            config["development_splits"]
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
