import argparse
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_INPUT = ROOT / "processed" / "role2"
DEFAULT_OUTPUT = ROOT / "processed" / "role2" / "windowing"

SPLITS = ["Train", "Validation", "Test"]

WINDOW_NS = 1_000_000_000

SCENARIO_REFERENCE_NS = {
    "Train": 3600 * WINDOW_NS,
    "Validation": 12600 * WINDOW_NS,
    "Test": 7200 * WINDOW_NS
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

REQUIRED_COLUMNS = [
    "split",
    "scenario",
    "run",
    "sender_id",
    "receiver_id",
    "rcvTime",
    "attacker",
    "class_id"
]


def validate_input(df):

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if df.empty:
        raise ValueError("Input dataset is empty")

    if not df["class_id"].isin(CLASS_NAMES).all():
        raise ValueError("Invalid class ID")

    if not df["attacker"].isin([0, 1]).all():
        raise ValueError("Invalid attacker label")

    if df["rcvTime"].isna().any():
        raise ValueError("Missing reception timestamps")

    if (df["rcvTime"] < 0).any():
        raise ValueError("Negative reception timestamps")

    normal = df["attacker"].eq(0)

    if not df.loc[normal, "class_id"].eq(0).all():
        raise ValueError(
            "Normal messages must have class_id 0"
        )

    attack = df["attacker"].eq(1)

    expected = df.loc[attack, "scenario"].map(
        SCENARIO_CLASSES
    )

    if expected.isna().any():
        raise ValueError("Unknown attack scenario")

    if not df.loc[attack, "class_id"].eq(expected).all():
        raise ValueError(
            "Attack labels do not match their scenarios"
        )

    return df


def get_window_class(window):

    attack_rows = window[window["attacker"] == 1]

    attack_classes = sorted(
        attack_rows["class_id"].unique().tolist()
    )

    if len(attack_classes) > 1:
        raise ValueError(
            "Multiple attack classes detected in one window"
        )

    if not attack_classes:
        return 0

    return int(attack_classes[0])


def create_four_class_windows(
    df,
    mode="audit",
    reference_ns=None
):

    df = validate_input(df.copy())

    if mode not in ["audit", "paper"]:
        raise ValueError("Invalid windowing mode")

    if mode == "paper" and type(reference_ns) is not int:
        raise ValueError(
            "Paper mode requires an integer reference time"
        )

    observations = []
    windows = []

    for (split, run), group in df.groupby(
        ["split", "run"],
        sort=True
    ):

        group = group.copy()

        scenarios = group["scenario"].unique()

        if len(scenarios) != 1:
            raise ValueError(
                f"Multiple scenarios in run: {run}"
            )

        scenario = str(scenarios[0])

        if mode == "audit":
            t0 = int(group["rcvTime"].min())
        else:
            t0 = reference_ns

        group["window_index"] = (
            (group["rcvTime"] - t0) // WINDOW_NS
        ).astype("int64")

        if group["window_index"].lt(0).any():
            raise ValueError(
                f"Timestamp before reference: {run}"
            )

        group["window_mode"] = mode

        group["window_id"] = (
            str(split) + "/" + str(run) + "/"
            + mode + "/"
            + group["window_index"].astype(str)
        )

        previous_index = None

        for index, window in group.groupby(
            "window_index",
            sort=True
        ):

            nodes = (
                set(window["sender_id"].astype(str))
                | set(window["receiver_id"].astype(str))
            )

            edges = window[
                ["sender_id", "receiver_id"]
            ].drop_duplicates()

            class_id = get_window_class(window)

            valid = len(nodes) >= 2 and len(edges) >= 1

            gap_before = (
                previous_index is not None
                and index > previous_index + 1
            )

            attack_count = int(
                window["attacker"].eq(1).sum()
            )

            normal_count = int(
                window["attacker"].eq(0).sum()
            )

            windows.append({
                "split": split,
                "run": run,
                "scenario": scenario,
                "mode": mode,
                "window_id": window["window_id"].iloc[0],
                "window_index": int(index),
                "reference_ns": t0,
                "window_start_ns": (
                    t0 + int(index) * WINDOW_NS
                ),
                "window_end_ns": (
                    t0 + (int(index) + 1) * WINDOW_NS
                ),
                "message_count": len(window),
                "normal_message_count": normal_count,
                "attack_message_count": attack_count,
                "node_count": len(nodes),
                "edge_count": len(edges),
                "class_id": class_id,
                "class_name": CLASS_NAMES[class_id],
                "label": CLASS_NAMES[class_id],
                "valid": valid,
                "gap_before": gap_before
            })

            previous_index = index

        observations.append(group)

    if not observations:
        raise ValueError("No windows were generated")

    observation_df = pd.concat(
        observations,
        ignore_index=True
    )

    window_df = pd.DataFrame(windows)

    return observation_df, window_df


def process_split(
    split,
    input_dir,
    output_dir,
    mode
):

    input_file = (
        input_dir / f"four_class_{split.lower()}.parquet"
    )

    if not input_file.exists():
        raise FileNotFoundError(input_file)

    print(f"\nLoading {split}...")

    df = pd.read_parquet(input_file)

    print("Input messages:", len(df))

    reference = SCENARIO_REFERENCE_NS[split]

    observations, windows = create_four_class_windows(
        df,
        mode=mode,
        reference_ns=reference if mode == "paper" else None
    )

    # Integrity checks
    assert len(observations) == len(df)

    assert windows["message_count"].sum() == len(df)

    assert windows["window_id"].is_unique

    assert windows["class_id"].isin(
        CLASS_NAMES
    ).all()

    assert windows["scenario"].nunique() == df[
        "scenario"
    ].nunique()

    # Save results
    messages_file = (
        output_dir /
        f"{split.lower()}_{mode}_messages.parquet"
    )

    windows_file = (
        output_dir /
        f"{split.lower()}_{mode}_windows.parquet"
    )

    observations.to_parquet(
        messages_file,
        index=False
    )

    windows.to_parquet(
        windows_file,
        index=False
    )

    # Verify saved files
    restored_messages = pd.read_parquet(messages_file)
    restored_windows = pd.read_parquet(windows_file)

    assert len(restored_messages) == len(df)

    assert len(restored_windows) == len(windows)

    assert restored_windows["window_id"].is_unique

    print(f"\n===== {split} WINDOW RESULTS =====")

    print("Messages:", len(observations))
    print("Total windows:", len(windows))
    print("Valid windows:", int(windows["valid"].sum()))
    print("Invalid windows:", int((~windows["valid"]).sum()))
    print("Gaps:", int(windows["gap_before"].sum()))

    print("\nWindow class distribution:")

    print(
        windows["class_name"]
        .value_counts()
        .reindex(CLASS_NAMES.values(), fill_value=0)
        .to_string()
    )

    print("\nScenario distribution:")

    print(
        windows.groupby(
            ["scenario", "class_name"]
        ).size().to_string()
    )

    print("\nSaved:", messages_file.name)
    print("Saved:", windows_file.name)
    print("Parquet verification: PASSED")

    return windows


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=SPLITS,
        action="append"
    )

    parser.add_argument(
        "--mode",
        choices=["audit", "paper"],
        default="audit"
    )

    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT
    )

    args = parser.parse_args()

    splits = args.split or SPLITS

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    summaries = []

    for split in splits:

        windows = process_split(
            split,
            args.input_dir,
            args.output_dir,
            args.mode
        )

        for scenario in sorted(
            windows["scenario"].unique()
        ):

            part = windows[
                windows["scenario"] == scenario
            ]

            for class_id, class_name in CLASS_NAMES.items():

                selected = part[
                    part["class_id"] == class_id
                ]

                summaries.append({
                    "split": split,
                    "mode": args.mode,
                    "scenario": scenario,
                    "class_id": class_id,
                    "class_name": class_name,
                    "windows": len(selected),
                    "valid_windows": int(
                        selected["valid"].sum()
                    )
                })

    summary_df = pd.DataFrame(summaries)

    summary_file = (
        args.output_dir /
        f"four_class_{args.mode}_summary.csv"
    )

    summary_df.to_csv(
        summary_file,
        index=False
    )

    print("\n===== WINDOWING COMPLETED =====")
    print("Summary:", summary_file)


if __name__ == "__main__":
    main()
