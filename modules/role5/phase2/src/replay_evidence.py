
import json
import pandas as pd

from development_loader import (
    load_split,
    load_config,
    OUTPUT
)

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


def analyze_evidence(df, window_ns):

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
        // window_ns
    )

    df["window_id"] = (
        df["split"] + "/" +
        df["run"] + "/audit/" +
        df["window_index"].astype(str)
    )

    df["payload_signature"] = df[
        PAYLOAD_FIELDS
    ].apply(
        lambda row: json.dumps(
            row.tolist(),
            default=str
        ),
        axis=1
    )

    local_keys = [
        "window_id",
        "receiver_file",
        "payload_signature"
    ]

    central_keys = [
        "window_id",
        "payload_signature"
    ]

    df["local_repeated_payload"] = (
        df.groupby(local_keys)["messageID"]
        .transform("nunique") > 1
    )

    df["central_repeated_payload"] = (
        df.groupby(central_keys)["messageID"]
        .transform("nunique") > 1
    )

    messages = (
        df.groupby([
            "window_id",
            "sender_alias",
            "messageID"
        ])
        .agg(
            local_evidence=(
                "local_repeated_payload", "max"
            ),
            central_evidence=(
                "central_repeated_payload", "max"
            )
        )
        .reset_index()
    )

    result = (
        messages.groupby([
            "window_id",
            "sender_alias"
        ])
        .agg(
            analyzed_messages=("messageID", "size"),
            local_evidence_messages=(
                "local_evidence", "sum"
            ),
            central_evidence_messages=(
                "central_evidence", "sum"
            )
        )
        .reset_index()
    )

    result["local_evidence_ratio"] = (
        result["local_evidence_messages"]
        / result["analyzed_messages"]
    )

    result["central_evidence_ratio"] = (
        result["central_evidence_messages"]
        / result["analyzed_messages"]
    )

    return result


def main():

    config = load_config()

    assert config["test_enabled"] is False
    assert config["attribution_target"] == "sender_alias"
    assert config["windowing_convention"] == "audit"

    frames = []

    for split in config["development_splits"]:

        df = load_split(split)

        result = analyze_evidence(
            df,
            config["window_duration_ns"]
        )

        frames.append(result)

        print(f"\n===== {split.upper()} =====")
        print("Candidate rows:", len(result))
        print(
            "Local evidence candidates:",
            (result["local_evidence_messages"] > 0).sum()
        )
        print(
            "Central evidence candidates:",
            (result["central_evidence_messages"] > 0).sum()
        )

    evidence = pd.concat(
        frames,
        ignore_index=True
    )

    previous = pd.read_csv(
        OUTPUT / "development_evidence.csv",
        dtype={"sender_alias": str}
    )

    evidence["sender_alias"] = (
        evidence["sender_alias"].astype(str)
    )

    result = previous.merge(
        evidence,
        on=["window_id", "sender_alias"],
        how="outer",
        indicator=True,
        validate="one_to_one"
    )

    assert result["_merge"].eq("both").all()

    result = result.drop(columns="_merge")

    assert len(result) == 26161

    assert (
        result["local_evidence_messages"]
        <= result["central_evidence_messages"]
    ).all()

    assert (
        result["analyzed_messages"]
        == result["unique_messages"]
    ).all()

    assert "attacker" not in result.columns
    assert "sender_id" not in result.columns
    assert "Test" not in result["split"].unique()

    result.to_csv(
        OUTPUT / "development_replay_evidence.csv",
        index=False
    )

    print("\n===== FINAL SUMMARY =====")
    print("Total candidates:", len(result))
    print("Total windows:", result["window_id"].nunique())

    print(
        "Local evidence candidates:",
        (result["local_evidence_messages"] > 0).sum()
    )

    print(
        "Central evidence candidates:",
        (result["central_evidence_messages"] > 0).sum()
    )

    print("Candidate alignment: PASSED")
    print("Evidence consistency: PASSED")
    print("Ground truth isolation: PASSED")
    print("Test isolation: PASSED")
    print("Replay evidence saved successfully")


if __name__ == "__main__":
    main()
