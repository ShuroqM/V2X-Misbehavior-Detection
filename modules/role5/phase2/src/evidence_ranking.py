
import pandas as pd

from development_loader import (
    load_config,
    OUTPUT
)


def rank_candidates(df):

    df = df.copy()

    df["local_score"] = df["local_evidence_ratio"]

    df["central_score"] = df["central_evidence_ratio"]

    df["local_rank"] = (
        df.groupby("window_id")["local_score"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    df["central_rank"] = (
        df.groupby("window_id")["central_score"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    df["candidate_count"] = (
        df.groupby("window_id")["sender_alias"]
        .transform("size")
    )

    df["local_supported"] = df["local_score"] > 0

    df["central_supported"] = df["central_score"] > 0

    return df


def main():

    config = load_config()

    assert config["test_enabled"] is False

    df = pd.read_csv(
        OUTPUT / "development_replay_evidence.csv",
        dtype={"sender_alias": str}
    )

    assert "attacker" not in df.columns
    assert "sender_id" not in df.columns

    assert set(df["split"]) == {
        "Train", "Validation"
    }

    result = rank_candidates(df)

    assert len(result) == 26161

    assert not result.duplicated(
        ["window_id", "sender_alias"]
    ).any()

    assert result["local_score"].between(0, 1).all()

    assert result["central_score"].between(0, 1).all()

    assert (
        result["local_score"]
        <= result["central_score"]
    ).all()

    assert (
        result["local_rank"]
        <= result["candidate_count"]
    ).all()

    assert (
        result["central_rank"]
        <= result["candidate_count"]
    ).all()

    result.to_csv(
        OUTPUT / "development_evidence_ranking.csv",
        index=False
    )

    for split in config["development_splits"]:

        part = result[result["split"] == split]

        print(f"\n===== {split.upper()} RANKING =====")

        print("Candidate rows:", len(part))

        print("Windows:", part["window_id"].nunique())

        print(
            "Local supported candidates:",
            part["local_supported"].sum()
        )

        print(
            "Central supported candidates:",
            part["central_supported"].sum()
        )

        print(
            "Windows with local evidence:",
            part.loc[
                part["local_supported"], "window_id"
            ].nunique()
        )

        print(
            "Windows with central evidence:",
            part.loc[
                part["central_supported"], "window_id"
            ].nunique()
        )

    print("\n===== RANKING SUMMARY =====")
    print("Total candidates:", len(result))
    print("Total windows:", result["window_id"].nunique())

    print("Ranking validation: PASSED")
    print("Ground truth isolation: PASSED")
    print("Test isolation: PASSED")
    print("Ranking saved successfully")


if __name__ == "__main__":
    main()
