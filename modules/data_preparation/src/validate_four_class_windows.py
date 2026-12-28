
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "processed" / "role2"
WINDOWS = DATA / "windowing"

EXPECTED = {
    "train": 150804,
    "validation": 71908,
    "test": 177036
}

CLASS_NAMES = {
    0: "Normal",
    1: "CPO",
    2: "CSO",
    3: "Replay"
}

SCENARIO_CLASSES = {
    "Normal": 0,
    "CPO": 1,
    "CSO": 2,
    "Replay": 3
}

WINDOW_NS = 1_000_000_000


def validate_split(split):

    print(f"\n===== {split.upper()} =====")

    source = pd.read_parquet(
        DATA / f"four_class_{split}.parquet"
    )

    messages = pd.read_parquet(
        WINDOWS / f"{split}_audit_messages.parquet"
    )

    windows = pd.read_parquet(
        WINDOWS / f"{split}_audit_windows.parquet"
    )

    # 1. Message preservation
    assert len(source) == EXPECTED[split]
    assert len(messages) == len(source)

    assert windows["message_count"].sum() == len(source)

    # 2. Unique windows
    assert windows["window_id"].is_unique

    # 3. Every message belongs to an existing window
    assert set(messages["window_id"]) == set(windows["window_id"])

    # 4. Message counts per window
    actual_counts = messages.groupby("window_id").size().to_dict()

    expected_counts = windows.set_index(
        "window_id"
    )["message_count"].to_dict()

    assert actual_counts == expected_counts

    # 5. Class and label consistency
    for _, window in windows.iterrows():

        cid = int(window["class_id"])

        assert window["class_name"] == CLASS_NAMES[cid]

        assert (
            window["normal_message_count"]
            + window["attack_message_count"]
            == window["message_count"]
        )

        if window["attack_message_count"] == 0:
            assert cid == 0

        else:
            expected_class = SCENARIO_CLASSES[
                window["scenario"]
            ]

            assert cid == expected_class

    # 6. No mixed attack classes
    attacks = messages[messages["attacker"] == 1]

    mixed = attacks.groupby(
        "window_id"
    )["class_id"].nunique()

    assert mixed.le(1).all()

    # 7. Scenario isolation
    assert messages.groupby(
        "window_id"
    )["scenario"].nunique().eq(1).all()

    # 8. Scenario and attack label consistency
    for _, row in attacks.iterrows():
        assert row["class_id"] == SCENARIO_CLASSES[
            row["scenario"]
        ]

    # 9. Graph validity
    assert windows["valid"].all()

    # 10. Window boundaries
    assert (
        windows["window_end_ns"]
        - windows["window_start_ns"]
    ).eq(WINDOW_NS).all()

    assert (
        windows["window_start_ns"]
        == windows["reference_ns"]
        + windows["window_index"] * WINDOW_NS
    ).all()

    assert windows["window_index"].ge(0).all()

    # 11. No duplicate source observations
    identity = [
        "scenario",
        "receiver_file",
        "source_row"
    ]

    if all(col in messages.columns for col in identity):
        assert not messages.duplicated(identity).any()

    print("Messages:", len(messages))
    print("Windows:", len(windows))
    print("Valid windows:", int(windows["valid"].sum()))
    print("Mixed attack windows: 0")
    print("Scenario isolation: PASSED")
    print("Label consistency: PASSED")
    print("Message preservation: PASSED")
    print("Window boundaries: PASSED")

    print("VALIDATION: PASSED")


def main():

    for split in EXPECTED:
        validate_split(split)

    print("\n==============================")
    print("ALL WINDOW VALIDATIONS PASSED")
    print("==============================")


if __name__ == "__main__":
    main()
