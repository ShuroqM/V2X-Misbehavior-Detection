import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from windowing import create_windows


def test_windowing():

    df = pd.DataFrame({
        "split": ["Train"] * 5,
        "run": ["test_run"] * 5,

        "rcvTime": [
            0,
            999999999,
            1000000000,
            1500000000,
            3000000000
        ],

        "sender_id": ["V1"] * 5,
        "receiver_id": ["V2"] * 5,
        "attacker": [0, 0, 1, 0, 0]
    })

    observations, windows = create_windows(
        df, mode="audit"
    )

    # No observation loss
    assert len(observations) == 5

    # Three non-empty windows
    assert len(windows) == 3

    # Correct window boundaries
    assert observations["window_index"].tolist() == [
        0, 0, 1, 1, 3
    ]

    # Correct message counts
    assert windows["message_count"].tolist() == [
        2, 2, 1
    ]

    # Correct labels
    assert windows["label"].tolist() == [
        "Normal", "Data Replay", "Normal"
    ]

    # Correct gap detection
    assert windows["gap_before"].tolist() == [
        False, False, True
    ]

    # Graph structural validity
    assert windows["valid"].all()

    print("Audit windowing tests: PASSED")

    # Paper mode with explicit reference
    obs, win = create_windows(
        df,
        mode="paper",
        reference_ns=0
    )

    assert len(obs) == 5
    assert len(win) == 3

    # Test a shifted reference
    obs, win = create_windows(
        df,
        mode="paper",
        reference_ns=-500000000
    )

    assert obs["window_index"].tolist() == [
        0, 1, 1, 2, 3
    ]

    assert len(win) == 4

    print("Paper windowing tests: PASSED")

def test_split_run_isolation():

    df = pd.DataFrame({
        "split": [
            "Train", "Train",
            "Train", "Train",
            "Test", "Test"
        ],

        "run": [
            "run_1", "run_1",
            "run_2", "run_2",
            "run_1", "run_1"
        ],

        "rcvTime": [
            0, 1000000000,
            0, 1000000000,
            0, 1000000000
        ],

        "sender_id": ["V1"] * 6,
        "receiver_id": ["V2"] * 6,
        "attacker": [0, 1, 0, 0, 1, 0]
    })

    obs, win = create_windows(df, mode="audit")

    assert len(obs) == 6
    assert len(win) == 6
    assert win["window_id"].is_unique

    assert win.groupby(
        ["split", "run"]
    ).ngroups == 3

    assert not win["gap_before"].any()

    assert win["label"].eq("Data Replay").sum() == 2

    assert win["message_count"].sum() == 6

    print("Split and run isolation: PASSED")

if __name__ == "__main__":
    test_windowing()
    test_split_run_isolation()
    print("ALL TESTS PASSED")
