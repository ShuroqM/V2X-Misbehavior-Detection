
import pandas as pd

from development_loader import (
    load_split,
    load_config,
    OUTPUT
)

WINDOW_NS = 1_000_000_000

PAYLOAD_FIELDS = [
    "sender_pos",
    "sender_pos_noise",
    "sender_spd",
    "sender_spd_noise",
    "sender_acl",
    "sender_acl_noise",
    "sender_hed",
    "sender_hed_noise",
    "sender_driversProfile"
]


def extract_evidence(df):

    columns = [
        "split",
        "run",
        "sender_alias",
        "messageID",
        "receiver_file",
        "rcvTime"
    ] + PAYLOAD_FIELDS

    df = df[columns].copy()

    df["reference_ns"] = (
        df.groupby(["split", "run"])["rcvTime"]
        .transform("min")
    )

    df["window_index"] = (
        (df["rcvTime"] - df["reference_ns"])
        // WINDOW_NS
    )

    keys = [
        "split",
        "run",
        "window_index",
        "sender_alias"
    ]

    evidence = (
        df.groupby(keys)
        .agg(
            observations=("messageID", "size"),
            unique_messages=("messageID", "nunique"),
            receiver_count=("receiver_file", "nunique"),
            unique_positions=("sender_pos", "nunique"),
            unique_speeds=("sender_spd", "nunique"),
            unique_accelerations=("sender_acl", "nunique"),
            unique_headings=("sender_hed", "nunique")
        )
        .reset_index()
    )

    evidence["observations_per_message"] = (
        evidence["observations"]
        / evidence["unique_messages"]
    )

    evidence["window_id"] = (
        evidence["split"] + "/" +
        evidence["run"] + "/audit/" +
        evidence["window_index"].astype(str)
    )

    return evidence


def main():

    config = load_config()

    assert config["test_enabled"] is False
    assert config["attribution_target"] == "sender_alias"

    frames = []

    for split in config["development_splits"]:

        df = load_split(split)

        evidence = extract_evidence(df)

        frames.append(evidence)

        print(f"\n===== {split.upper()} EVIDENCE =====")
        print("Windows:", evidence["window_id"].nunique())
        print("Evidence rows:", len(evidence))

    result = pd.concat(frames, ignore_index=True)

    assert "attacker" not in result.columns
    assert "sender_id" not in result.columns
    assert "Test" not in result["split"].unique()

    assert not result.duplicated(
        ["window_id", "sender_alias"]
    ).any()

    candidates = pd.read_csv(
        OUTPUT / "development_candidates.csv"
    )

    keys = ["window_id", "sender_alias"]

    alignment = candidates[keys].merge(
        result[keys],
        on=keys,
        how="outer",
        indicator=True,
        validate="one_to_one"
    )

    assert alignment["_merge"].eq("both").all()

    result.to_csv(
        OUTPUT / "development_evidence.csv",
        index=False
    )

    print("\n===== EVIDENCE SUMMARY =====")
    print("Total windows:", result["window_id"].nunique())
    print("Total evidence rows:", len(result))
    print("Candidate alignment: PASSED")
    print("Ground truth isolation: PASSED")
    print("Test isolation: PASSED")
    print("Evidence extraction: PASSED")


if __name__ == "__main__":
    main()
