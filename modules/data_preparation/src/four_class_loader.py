import json
import math
import argparse
from pathlib import Path

import pandas as pd
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data"
OUTPUT_ROOT = ROOT / "processed" / "role2"

SPLITS = ["Train", "Validation", "Test"]

SCENARIOS = {
    "InTAS_highway_2": {
        "name": "Normal",
        "class_id": 0
    },
    "InTAS_highway_2_constantPositionOffset": {
        "name": "CPO",
        "class_id": 1
    },
    "InTAS_highway_2_constantSpeedOffset": {
        "name": "CSO",
        "class_id": 2
    },
    "InTAS_highway_2_dataReplay": {
        "name": "Replay",
        "class_id": 3
    }
}

CLASS_NAMES = {
    0: "Normal",
    1: "CPO",
    2: "CSO",
    3: "Replay"
}

FEATURES = [
    "position_x",
    "position_y",
    "speed_x",
    "speed_y",
    "acceleration_x",
    "acceleration_y",
    "heading",
    "distance"
]


def parse_vector(value, field):

    if isinstance(value, str):
        parts = value.split(",")

    elif isinstance(value, (list, tuple)):
        parts = value

    else:
        raise ValueError(f"Invalid vector: {field}")

    if len(parts) != 3:
        raise ValueError(f"Expected 3 coordinates: {field}")

    result = [float(x) for x in parts]

    if not all(math.isfinite(x) for x in result):
        raise ValueError(f"Non-finite vector: {field}")

    return result


def extract_features(message):

    sender = message["sender"]
    receiver = message["receiver"]

    sender_pos = parse_vector(
        sender["pos"], "sender.pos"
    )

    receiver_pos = parse_vector(
        receiver["pos"], "receiver.pos"
    )

    speed = float(sender["spd"])
    acceleration = float(sender["acl"])
    heading = float(sender["hed"])

    if not all(map(math.isfinite, [
        speed, acceleration, heading
    ])):
        raise ValueError("Invalid physical values")

    theta = math.radians(heading)

    # SUMO navigation convention
    speed_x = speed * math.sin(theta)
    speed_y = speed * math.cos(theta)

    acceleration_x = acceleration * math.sin(theta)
    acceleration_y = acceleration * math.cos(theta)

    # Euclidean sender-to-receiver distance
    distance = math.dist(sender_pos, receiver_pos)

    return {
        "position_x": sender_pos[0],
        "position_y": sender_pos[1],
        "speed_x": speed_x,
        "speed_y": speed_y,
        "acceleration_x": acceleration_x,
        "acceleration_y": acceleration_y,
        "heading": heading,
        "distance": distance
    }


def get_label(folder_name, message):

    config = SCENARIOS[folder_name]

    if folder_name == "InTAS_highway_2":

        raw_attacker = message.get("attacker")

        if raw_attacker not in (None, 0, "0"):
            raise ValueError(
                "Unexpected attack label in baseline"
            )

        return 0, 0

    raw_attacker = message.get("attacker")

    if raw_attacker not in (0, 1, "0", "1"):
        raise ValueError(
            f"Invalid attacker label in {folder_name}"
        )

    attacker = int(raw_attacker)

    if attacker == 0:
        return 0, 0

    return config["class_id"], 1


def load_scenario(folder_name, split, limit=None):

    folder = DATA_ROOT / folder_name / split

    if not folder.exists():
        raise FileNotFoundError(folder)

    rows = []
    count = 0

    files = sorted(folder.rglob("*.json"))

    for file in files:

        if limit is not None and count >= limit:
            break

        with open(file, encoding="utf-8") as f:
            messages = json.load(f)

        receiver_id = file.stem

        run_folder = (
            file.parent.relative_to(folder).as_posix()
        )

        run = f"{folder_name}/{run_folder}"

        for index, message in enumerate(messages):

            if limit is not None and count >= limit:
                break

            class_id, attacker = get_label(
                folder_name, message
            )

            features = extract_features(message)

            send_time = int(message["sendTime"])
            receive_time = int(message["rcvTime"])

            if receive_time < send_time:
                raise ValueError(
                    f"Invalid timestamps in {file}"
                )

            row = {
                "split": split,
                "scenario": SCENARIOS[folder_name]["name"],
                "run": run,
                "receiver_file": file.relative_to(
                    DATA_ROOT
                ).as_posix(),
                "receiver_id": receiver_id,
                "source_row": index,
                "sender_id": str(message["sender_id"]),
                "receiver_id_node": receiver_id,
                "sender_alias": int(message["sender_alias"]),
                "messageID": int(message["messageID"]),
                "sendTime": send_time,
                "rcvTime": receive_time,
                "message_age_ns": receive_time - send_time,
                "attacker": attacker,
                "class_id": class_id,
                "class_name": CLASS_NAMES[class_id]
            }

            row.update(features)

            rows.append(row)
            count += 1

    return rows


def validate_data(df):

    if df.empty:
        raise ValueError("Dataset is empty")

    assert df["class_id"].isin([0, 1, 2, 3]).all()

    assert df["attacker"].isin([0, 1]).all()

    assert (df["rcvTime"] >= df["sendTime"]).all()

    assert (df["message_age_ns"] >= 0).all()

    assert df["sender_id"].notna().all()

    assert df["receiver_id_node"].notna().all()

    assert np.isfinite(
        df[FEATURES].to_numpy(dtype=float)
    ).all()

    
    for _, group in df.groupby(
        ["split", "run", "receiver_file"]
    ):

        ordered = group.sort_values("source_row")

        assert ordered["rcvTime"].is_monotonic_increasing, (
            f"Reception timestamps out of order: "
            f"{group['receiver_file'].iloc[0]}"
        )

    return df


def build_split(split, limit=None):

    rows = []

    print(f"\nLoading {split}...")

    for folder_name in SCENARIOS:

        scenario_rows = load_scenario(
            folder_name,
            split,
            limit
        )

        print(
            SCENARIOS[folder_name]["name"],
            "messages:",
            len(scenario_rows)
        )

        rows.extend(scenario_rows)

    df = pd.DataFrame(rows)

    df = validate_data(df)

    return df


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=SPLITS,
        action="append"
    )

    parser.add_argument(
        "--limit-per-scenario",
        type=int,
        default=None
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_ROOT
    )

    args = parser.parse_args()

    if args.limit_per_scenario is not None:
        if args.limit_per_scenario <= 0:
            raise ValueError("Limit must be positive")

    splits = args.split or SPLITS

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    distributions = []
    report = {}

    for split in splits:

        df = build_split(
            split,
            args.limit_per_scenario
        )

        output_file = (
            args.output_dir /
            f"four_class_{split.lower()}.parquet"
        )

        df.to_parquet(output_file, index=False)

        restored = pd.read_parquet(output_file)

        assert len(restored) == len(df)

        pd.testing.assert_frame_equal(df, restored)

        counts = df["class_id"].value_counts().sort_index()

        print(f"\n===== {split} RESULTS =====")
        print("Total messages:", len(df))
        print("Features:", len(FEATURES))

        for class_id, class_name in CLASS_NAMES.items():

            amount = int(counts.get(class_id, 0))

            print(
                f"{class_id} - {class_name}: {amount}"
            )

            distributions.append({
                "split": split,
                "class_id": class_id,
                "class_name": class_name,
                "messages": amount
            })

        print("Saved:", output_file)
        print("Parquet verification: PASSED")

        report[split] = {
            "total_messages": len(df),
            "columns": len(df.columns),
            "features": FEATURES,
            "scenarios": sorted(
                df["scenario"].unique().tolist()
            )
        }

    distribution_df = pd.DataFrame(distributions)

    distribution_df.to_csv(
        args.output_dir / "class_distribution.csv",
        index=False
    )

    with open(
        args.output_dir / "schema_report.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            report,
            f,
            indent=4,
            ensure_ascii=False
        )

    print("\nAll requested splits completed.")


if __name__ == "__main__":
    main()
