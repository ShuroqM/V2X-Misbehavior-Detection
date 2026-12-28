
import sys
import unittest
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from time_aware_evaluation import time_aware_candidates


def observation(window, message, alias,
                signature="P1", receiver="R1",
                run="run_01"):

    return {
        "split": "Train",
        "run": run,
        "window_index": window,
        "window_id": f"Train/{run}/audit/{window}",
        "messageID": message,
        "sender_alias": alias,
        "signature": signature,
        "receiver_file": receiver
    }


class TestTimeAware(unittest.TestCase):

    def test_no_future_leakage(self):

        first = observation(0, 1, "A")
        later = observation(1, 2, "B")

        prefix = pd.DataFrame([first])
        full = pd.DataFrame([first, later])

        for mode in ["local", "central"]:

            before = time_aware_candidates(prefix, mode)
            after = time_aware_candidates(full, mode)

            window = first["window_id"]

            self.assertEqual(
                before.get(window, set()),
                after.get(window, set())
            )

    def test_historical_evidence(self):

        data = pd.DataFrame([
            observation(0, 1, "A"),
            observation(1, 2, "B")
        ])

        result = time_aware_candidates(data, "central")

        self.assertEqual(
            result.get("Train/run_01/audit/0", set()),
            set()
        )

        self.assertEqual(
            result["Train/run_01/audit/1"],
            {"B"}
        )

    def test_duplicate_reception(self):

        data = pd.DataFrame([
            observation(0, 1, "A", receiver="R1"),
            observation(0, 1, "A", receiver="R2")
        ])

        result = time_aware_candidates(data, "central")

        self.assertEqual(result, {})

    def test_receiver_isolation(self):

        data = pd.DataFrame([
            observation(0, 1, "A", receiver="R1"),
            observation(1, 2, "B", receiver="R2")
        ])

        local = time_aware_candidates(data, "local")
        central = time_aware_candidates(data, "central")

        self.assertEqual(local, {})

        self.assertEqual(
            central["Train/run_01/audit/1"],
            {"B"}
        )

    def test_run_isolation(self):

        data = pd.DataFrame([
            observation(0, 1, "A", run="run_01"),
            observation(1, 2, "B", run="run_02")
        ])

        result = time_aware_candidates(data, "central")

        self.assertEqual(result, {})

    def test_different_payloads(self):

        data = pd.DataFrame([
            observation(0, 1, "A", signature="P1"),
            observation(1, 2, "B", signature="P2")
        ])

        result = time_aware_candidates(data, "central")

        self.assertEqual(result, {})

    def test_same_alias(self):

        data = pd.DataFrame([
            observation(0, 1, "A"),
            observation(1, 2, "A")
        ])

        result = time_aware_candidates(data, "central")

        self.assertEqual(result, {})

    def test_deterministic_output(self):

        data = pd.DataFrame([
            observation(0, 1, "A"),
            observation(1, 2, "B"),
            observation(2, 3, "C")
        ])

        original = time_aware_candidates(data, "central")

        shuffled = time_aware_candidates(
            data.sample(frac=1, random_state=42),
            "central"
        )

        self.assertEqual(original, shuffled)


if __name__ == "__main__":
    unittest.main(verbosity=2)
