
import pandas as pd

from development_loader import (
    load_split,
    load_config,
    OUTPUT
)


def historical_context(df, window_ns):

    columns = [
        "split",
        "run",
        "sender_alias",
        "messageID",
        "receiver_file",
        "rcvTime"
    ]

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

    result = (
        df.groupby([
            "split",
            "run",
            "window_id",
            "window_index",
            "sender_alias"
        ])
        .agg(
            first_observation_ns=("rcvTime", "min"),
            last_observation_ns=("rcvTime", "max"),
            historical_messages=("messageID", "nunique"),
            historical_receivers=("receiver_file", "nunique")
        )
        .reset_index()
    )

    result = result.sort_values([
        "split",
        "run",
        "sender_alias",
        "window_index"
    ])

    groups = result.groupby([
        "split",
        "run",
        "sender_alias"
    ])

    result["previous_window"] = (
        groups["window_index"].shift(1)
    )

    result["previous_observation_ns"] = (
        groups["last_observation_ns"].shift(1)
    )

    result["previous_windows_count"] = (
        groups.cumcount()
    )

    result["window_gap"] = (
        result["window_index"]
        - result["previous_window"]
    )

    result["has_history"] = (
        result["previous_windows_count"] > 0
    )

    result["observation_gap_seconds"] = (
        result["first_observation_ns"]
        - result["previous_observation_ns"]
    ) / 1_000_000_000

    return result


def main():

    config = load_config()

    assert config["test_enabled"] is False
    assert config["windowing_convention"] == "audit"
    assert config["historical_analysis_enabled"] is True

    frames = []

    for split in config["development_splits"]:

        df = load_split(split)

        result = historical_context(
            df,
            config["window_duration_ns"]
        )

        frames.append(result)

        print(f"\n===== {split.upper()} HISTORY =====")
        print("Candidate rows:", len(result))
        print("Candidates with history:",
              result["has_history"].sum())
        print("Candidates without history:",
              (~result["has_history"]).sum())

    history = pd.concat(frames, ignore_index=True)

    previous = pd.read_csv(
        OUTPUT / "development_replay_evidence.csv",
        dtype={"sender_alias": str}
    )

    history["sender_alias"] = (
        history["sender_alias"].astype(str)
    )

    keys = ["window_id", "sender_alias"]

    alignment = previous[keys].merge(
        history[keys],
        on=keys,
        how="outer",
        indicator=True,
        validate="one_to_one"
    )

    assert alignment["_merge"].eq("both").all()

    assert len(history) == 26161

    assert "attacker" not in history.columns
    assert "sender_id" not in history.columns
    assert "Test" not in history["split"].unique()

    assert (
        history["window_gap"].dropna() > 0
    ).all()

    history.to_csv(
        OUTPUT / "development_historical_context.csv",
        index=False
    )

    print("\n===== HISTORICAL SUMMARY =====")
    print("Total candidates:", len(history))
    print("Total windows:", history["window_id"].nunique())
    print("Candidates with history:",
          history["has_history"].sum())
    print("Candidates without history:",
          (~history["has_history"]).sum())

    print("Candidate alignment: PASSED")
    print("Temporal consistency: PASSED")
    print("Ground truth isolation: PASSED")
    print("Test isolation: PASSED")
    print("Historical context saved successfully")


if __name__ == "__main__":
    main()
