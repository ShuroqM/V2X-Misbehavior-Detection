
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "processed" / "role2"
WINDOWS = DATA / "paper_windowing"

EXPECTED = {
    "train": 150804,
    "validation": 71908,
    "test": 177036
}

REFERENCES = {
    "train": 3600_000_000_000,
    "validation": 12600_000_000_000,
    "test": 7200_000_000_000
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
        WINDOWS / f"{split}_paper_messages.parquet"
    )

    windows = pd.read_parquet(
        WINDOWS / f"{split}_paper_windows.parquet"
    )

    reference = REFERENCES[split]

    # 1. Message preservation
    assert len(source) == EXPECTED[split]
    assert len(messages) == len(source)

    assert windows["message_count"].sum() == len(source)

    # 2. Paper mode reference
    assert messages["window_mode"].eq("paper").all()
    assert windows["mode"].eq("paper").all()

    assert windows["reference_ns"].eq(reference).all()

    # 3. Unique windows
    assert windows["window_id"].is_unique

    # 4. Every message belongs to an existing window
    assert set(messages["window_id"]) == set(
        windows["window_id"]
    )

    # 5. Correct window index
    expected_index = (
        (messages["rcvTime"] - reference) // WINDOW_NS
    )

    assert messages["window_index"].eq(
        expected_index
    ).all()

    assert messages["window_index"].ge(0).all()

    # 6. Window class consistency
    attacks = messages[messages["attacker"] == 1]

    attack_classes = attacks.groupby(
        "window_id"
    )["class_id"].nunique()

    assert attack_classes.le(1).all()

    attack_labels = attacks.groupby(
        "window_id"
    )["class_id"].first()

    expected_labels = (
        windows["window_id"]
        .map(attack_labels)
        .fillna(0)
        .astype(int)
    )

    assert windows["class_id"].eq(
        expected_labels
    ).all()

    # 7. Class names
    expected_names = windows["class_id"].map(
        CLASS_NAMES
    )

    assert windows["class_name"].eq(
        expected_names
    ).all()

    # 8. Scenario isolation
    assert messages.groupby(
        "window_id"
    )["scenario"].nunique().eq(1).all()

    # 9. Attack scenario consistency
    for _, row in attacks.iterrows():

        assert row["class_id"] == (
            SCENARIO_CLASSES[row["scenario"]]
        )

    # 10. Message counts
    
    counts = messages.groupby("window_id").agg(
        message_count=("window_id", "size"),
        normal_count=("attacker", lambda x: (x == 0).sum()),
        attack_count=("attacker", lambda x: (x == 1).sum())
    )

    indexed = windows.set_index("window_id")

    # Align both tables using the same window IDs
    counts = counts.reindex(indexed.index)

    comparisons = [
        ("message_count", "message_count"),
        ("normal_message_count", "normal_count"),
        ("attack_message_count", "attack_count")
    ]

    for window_column, message_column in comparisons:

        expected = indexed[window_column].astype("int64")
        actual = counts[message_column].astype("int64")

        mismatch = expected.ne(actual)

        if mismatch.any():

            print(f"\nMismatch in {window_column}:")

            print(pd.DataFrame({
                "windows_file": expected[mismatch],
                "messages_file": actual[mismatch]
            }).head(10))

            raise AssertionError(
                f"Message count mismatch: {window_column}"
            )

    print("Message counts per window: PASSED")


    # 11. Graph validity
    assert windows["valid"].all()

    # 12. One-second window boundaries
    assert (
        windows["window_end_ns"]
        - windows["window_start_ns"]
    ).eq(WINDOW_NS).all()

    assert (
        windows["window_start_ns"]
        == reference
        + windows["window_index"] * WINDOW_NS
    ).all()

    # 13. Duplicate source rows
    identity = [
        "scenario",
        "receiver_file",
        "source_row"
    ]

    assert not messages.duplicated(identity).any()

    print("Messages:", len(messages))
    print("Windows:", len(windows))
    print("Reference time: PASSED")
    print("Message preservation: PASSED")
    print("Paper window indices: PASSED")
    print("Class consistency: PASSED")
    print("Scenario isolation: PASSED")
    print("Mixed attack windows: 0")
    print("Graph validity: PASSED")
    print("VALIDATION: PASSED")


def main():

    for split in EXPECTED:
        validate_split(split)

    print("\n================================")
    print("ALL PAPER MODE TESTS PASSED")
    print("================================")


if __name__ == "__main__":
    main()
