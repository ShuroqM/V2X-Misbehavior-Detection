
import json
import pandas as pd

from development_loader import (
    load_split,
    load_config,
    OUTPUT
)

from replay_evidence import PAYLOAD_FIELDS


def analyze_payload_history(df, window_ns):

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
            default=str,
            sort_keys=True
        ),
        axis=1
    )

    result = (
        df.groupby([
            "window_id",
            "sender_alias"
        ])
        .agg(
            payload_observations=(
                "payload_signature", "size"
            ),
            distinct_payloads=(
                "payload_signature", "nunique"
            ),
            payload_message_count=(
                "messageID", "nunique"
            )
        )
        .reset_index()
    )

    result["payload_diversity"] = (
        result["distinct_payloads"]
        / result["payload_observations"]
    )

    return result


def main():

    config = load_config()

    assert config["test_enabled"] is False
    assert config["historical_analysis_enabled"] is True
    assert config["windowing_convention"] == "audit"

    frames = []

    for split in config["development_splits"]:

        df = load_split(split)

        result = analyze_payload_history(
            df,
            config["window_duration_ns"]
        )

        frames.append(result)

        print(f"\n===== {split.upper()} PAYLOAD =====")
        print("Candidate rows:", len(result))

    payload = pd.concat(
        frames,
        ignore_index=True
    )

    history = pd.read_csv(
        OUTPUT / "development_historical_context.csv",
        dtype={"sender_alias": str}
    )

    payload["sender_alias"] = (
        payload["sender_alias"].astype(str)
    )

    result = history.merge(
        payload,
        on=["window_id", "sender_alias"],
        how="outer",
        indicator=True,
        validate="one_to_one"
    )

    assert result["_merge"].eq("both").all()

    result = result.drop(columns="_merge")

    assert len(result) == 26161

    assert result["payload_diversity"].between(
        0, 1
    ).all()

    assert "attacker" not in result.columns
    assert "sender_id" not in result.columns
    assert "Test" not in result["split"].unique()

    result.to_csv(
        OUTPUT / "development_historical_payload.csv",
        index=False
    )

    print("\n===== PAYLOAD SUMMARY =====")
    print("Total candidates:", len(result))
    print("Total windows:",
          result["window_id"].nunique())

    print("Candidate alignment: PASSED")
    print("Payload validation: PASSED")
    print("Ground truth isolation: PASSED")
    print("Test isolation: PASSED")
    print("Historical payload summary saved")


if __name__ == "__main__":
    main()
