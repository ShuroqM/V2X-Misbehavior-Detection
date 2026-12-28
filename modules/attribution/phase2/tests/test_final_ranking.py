
import sys
import unittest
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from final_ranking import rank_candidates


class TestFinalRanking(unittest.TestCase):

    def make_data(self, rows):

        return pd.DataFrame(
            rows,
            columns=[
                "window_id",
                "sender_alias",
                "messageID"
            ]
        )

    def test_unique_candidate(self):

        data = self.make_data([
            ("W1", "A", 1),
            ("W1", "B", 2)
        ])

        selected, ranking = rank_candidates(
            data, {"W1": {"A"}}, "central"
        )

        self.assertEqual(selected, {"W1": {"A"}})
        self.assertEqual(
            ranking.iloc[0]["status"], "Selected"
        )

    def test_ambiguous_candidates(self):

        data = self.make_data([
            ("W1", "A", 1),
            ("W1", "B", 2)
        ])

        selected, ranking = rank_candidates(
            data, {"W1": {"A", "B"}}, "central"
        )

        self.assertEqual(selected, {})
        self.assertEqual(
            ranking.iloc[0]["status"], "Ambiguous"
        )

    def test_abstention(self):

        data = self.make_data([
            ("W1", "A", 1)
        ])

        selected, ranking = rank_candidates(
            data, {}, "central"
        )

        self.assertEqual(selected, {})
        self.assertEqual(
            ranking.iloc[0]["status"], "Abstain"
        )

    def test_unique_highest_score(self):

        data = self.make_data([
            ("W1", "A", 1),
            ("W1", "A", 2),
            ("W1", "B", 3)
        ])

        selected, _ = rank_candidates(
            data, {"W1": {"A", "B"}}, "central"
        )

        self.assertEqual(selected, {"W1": {"A"}})

    def test_duplicate_reception(self):

        data = self.make_data([
            ("W1", "A", 1),
            ("W1", "A", 1),
            ("W1", "B", 2)
        ])

        selected, ranking = rank_candidates(
            data, {"W1": {"A", "B"}}, "central"
        )

        self.assertEqual(selected, {})
        self.assertEqual(
            ranking.iloc[0]["status"], "Ambiguous"
        )

    def test_window_isolation(self):

        data = self.make_data([
            ("W1", "A", 1),
            ("W1", "B", 2),
            ("W2", "A", 3),
            ("W2", "A", 4)
        ])

        selected, ranking = rank_candidates(
            data, {"W1": {"A", "B"}}, "central"
        )

        self.assertEqual(selected, {})

        statuses = ranking.set_index(
            "window_id"
        )["status"].to_dict()

        self.assertEqual(statuses["W1"], "Ambiguous")
        self.assertEqual(statuses["W2"], "Abstain")


if __name__ == "__main__":
    unittest.main(verbosity=2)
