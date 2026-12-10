import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "InTAS_highway_2_dataReplay"
OUTPUT_PATH = ROOT / "processed"

SPLITS = ["Train", "Validation", "Test"]


def flatten_state(state, prefix):
    result = {}

    for field, value in state.items():
        if field in ["pos", "pos_noise"]:
            parts = value.split(",")

            if len(parts) != 3:
                raise ValueError(f"Invalid vector: {value}")

            for axis, number in zip(["x", "y", "z"], parts):
                result[f"{prefix}_{field}_{axis}"] = float(number)
        else:
            result[f"{prefix}_{field}"] = value

    return result


def validate_data(df):

    integer_columns = [
        "source_row",
        "sender_alias",
        "messageID",
        "attacker",
        "sendTime",
        "rcvTime"
    ]

    for col in integer_columns:

        assert df[col].notna().all(), (
            f"Missing values in {col}"
        )

        assert pd.api.types.is_integer_dtype(df[col]), (
            f"Non-integer values in {col}"
        )

        df[col] = df[col].astype("int64")

    assert df["attacker"].isin([0, 1]).all(), (
        "Invalid attacker labels"
    )

    assert (df["rcvTime"] >= df["sendTime"]).all(), (
        "Invalid message timestamps"
    )

    assert (df["sendTime"] >= 0).all(), (
        "Negative timestamps"
    )

    assert df["sender_id"].notna().all()
    assert df["receiver_id"].notna().all()

    for _, group in df.groupby(
        ["split", "run", "receiver_file"]
    ):
        ordered = group.sort_values("source_row")

        assert ordered["rcvTime"].is_monotonic_increasing, (
            "Reception timestamps out of order"
        )

    df["message_age_ns"] = df["rcvTime"] - df["sendTime"]

    return df


def load_split(split):

    rows = []
    split_path = DATA_PATH / split

    for file in sorted(split_path.rglob("*.json")):

        with open(file, "r", encoding="utf-8") as f:
            messages = json.load(f)

        receiver_id = file.stem
        run = file.parent.relative_to(split_path).as_posix()

        for index, message in enumerate(messages):

            for field in ["sendTime", "rcvTime"]:

                if type(message[field]) is not int:
                    raise ValueError(
                        f"Invalid timestamp {field} in {file}"
                    )

            row = {
                "split": split,
                "run": run,
                "receiver_file": file.relative_to(DATA_PATH).as_posix(),
                "receiver_id": receiver_id,
                "source_row": index,
                "sender_id": message["sender_id"],
                "sender_alias": message["sender_alias"],
                "messageID": message["messageID"],
                "attacker": message["attacker"],
                "sendTime": message["sendTime"],
                "rcvTime": message["rcvTime"]
            }

            row.update(flatten_state(message["sender"], "sender"))
            row.update(flatten_state(message["receiver"], "receiver"))

            rows.append(row)

    df = pd.DataFrame(rows)
    df = validate_data(df)

    return df


if __name__ == "__main__":

    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

    expected_counts = {
        "Train": 37701,
        "Validation": 17977,
        "Test": 44259
    }

    for split in SPLITS:

        df = load_split(split)

        assert len(df) == expected_counts[split]

        output_file = OUTPUT_PATH / f"{split.lower()}.parquet"

        df.to_parquet(output_file, index=False)

        restored = pd.read_parquet(output_file)

        pd.testing.assert_frame_equal(df, restored)

        print(f"\nSplit: {split}")
        print(f"Messages: {len(df)}")
        print(f"Columns: {len(df.columns)}")
        print(f"sendTime dtype: {df['sendTime'].dtype}")
        print(f"rcvTime dtype: {df['rcvTime'].dtype}")
        print(f"Normal: {(df['attacker'] == 0).sum()}")
        print(f"Attack: {(df['attacker'] == 1).sum()}")
        print(f"Saved: {output_file.name}")
        print("Parquet verification: PASSED")