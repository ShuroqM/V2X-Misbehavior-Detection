
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data"

CONFIG = ROOT / "phase2" / "config" / "attribution_config.json"

OUTPUT = ROOT / "phase2" / "outputs"

OUTPUT.mkdir(parents=True, exist_ok=True)


def load_config():

    with open(CONFIG, encoding="utf-8") as f:
        return json.load(f)


def load_split(split):

    config = load_config()

    if split not in config["development_splits"]:
        raise ValueError(
            f"Split {split} is not allowed during development."
        )

    split_path = DATA / split

    files = sorted(split_path.rglob("*.json"))

    if not files:
        raise FileNotFoundError(split_path)

    rows = []

    for file in files:

        run = file.parent.relative_to(split_path).as_posix()

        with open(file, encoding="utf-8") as f:
            messages = json.load(f)

        for index, msg in enumerate(messages):

            rows.append({
                "split": split,
                "run": run,
                "receiver_file": file.relative_to(split_path).as_posix(),
                "source_row": index,
                "messageID": msg["messageID"],
                "sender_alias": msg["sender_alias"],
                "sender_id": msg["sender_id"],
                "sendTime": msg["sendTime"],
                "rcvTime": msg["rcvTime"],
                "attacker": msg["attacker"],

                "sender_pos": msg["sender"]["pos"],
                "sender_pos_noise": msg["sender"]["pos_noise"],
                "sender_spd": msg["sender"]["spd"],
                "sender_spd_noise": msg["sender"]["spd_noise"],
                "sender_acl": msg["sender"]["acl"],
                "sender_acl_noise": msg["sender"]["acl_noise"],
                "sender_hed": msg["sender"]["hed"],
                "sender_hed_noise": msg["sender"]["hed_noise"],
                "sender_driversProfile": msg["sender"]["driversProfile"]
            })

    df = pd.DataFrame(rows)

    print("Loader path:", __file__)
    print("Loaded columns:", df.columns.tolist())

    assert df["sender_alias"].notna().all()

    assert df["sender_id"].notna().all()

    assert df["attacker"].isin([0, 1]).all()

    assert (df["rcvTime"] >= df["sendTime"]).all()

    print(f"\n===== {split.upper()} =====")
    print("Files:", len(files))
    print("Observations:", len(df))
    print("Normal:", (df["attacker"] == 0).sum())
    print("Attack:", (df["attacker"] == 1).sum())

    return df


def main():

    config = load_config()

    assert config["test_enabled"] is False

    frames = []

    for split in config["development_splits"]:
        frames.append(load_split(split))

    df = pd.concat(frames, ignore_index=True)

    assert "Test" not in df["split"].unique()

    assert len(df) == 55678

    summary = (
        df.groupby(["split", "attacker"])
        .size()
        .reset_index(name="observations")
    )

    summary.to_csv(
        OUTPUT / "development_data_summary.csv",
        index=False
    )

    print("\n===== DEVELOPMENT SUMMARY =====")
    print("Total observations:", len(df))
    print("Total normal:", (df["attacker"] == 0).sum())
    print("Total attack:", (df["attacker"] == 1).sum())

    print("Test isolation: PASSED")
    print("Data validation: PASSED")
    print("Summary saved successfully")


if __name__ == "__main__":
    main()
