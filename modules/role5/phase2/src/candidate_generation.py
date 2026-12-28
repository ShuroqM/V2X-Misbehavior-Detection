
import pandas as pd
from development_loader import load_split, load_config, OUTPUT

WINDOW_NS = 1_000_000_000


def generate_candidates(df):

    # Keep only observable information
    df = df[
        [
            "split",
            "run",
            "rcvTime",
            "sender_alias",
            "messageID",
            "receiver_file"
        ]
    ].copy()

    df["reference_ns"] = (
        df.groupby(["split", "run"])["rcvTime"]
        .transform("min")
    )

    df["window_index"] = (
        (df["rcvTime"] - df["reference_ns"])
        // WINDOW_NS
    )

    candidates = (
        df.groupby([
            "split",
            "run",
            "window_index",
            "sender_alias"
        ])
        .agg(
            observations=("messageID", "size"),
            unique_messages=("messageID", "nunique"),
            receiver_count=("receiver_file", "nunique")
        )
        .reset_index()
    )

    candidates["window_id"] = (
        candidates["split"] + "/" +
        candidates["run"] + "/audit/" +
        candidates["window_index"].astype(str)
    )

    return candidates


def main():

    config = load_config()

    assert config["target_approved"] is True
    assert config["attribution_target"] == "sender_alias"
    assert config["test_enabled"] is False

    frames = []

    for split in config["development_splits"]:

        df = load_split(split)

        candidates = generate_candidates(df)

        frames.append(candidates)

        print(f"\n===== {split.upper()} CANDIDATES =====")
        print("Windows:", candidates["window_id"].nunique())
        print("Candidate rows:", len(candidates))

    result = pd.concat(frames, ignore_index=True)

    assert "attacker" not in result.columns
    assert "sender_id" not in result.columns
    assert "Test" not in result["split"].unique()

    assert not result.duplicated(
        subset=["window_id", "sender_alias"]
    ).any()

    result.to_csv(
        OUTPUT / "development_candidates.csv",
        index=False
    )

    print("\n===== FINAL SUMMARY =====")
    print("Total windows:", result["window_id"].nunique())
    print("Total candidate rows:", len(result))
    print("Ground truth isolation: PASSED")
    print("Test isolation: PASSED")
    print("Candidate generation: PASSED")


if __name__ == "__main__":
    main()
