
import pandas as pd

from development_loader import load_config, OUTPUT


def main():

    config = load_config()

    assert config["test_enabled"] is False
    assert config["windowing_convention"] == "audit"

    evidence = pd.read_csv(
        OUTPUT / "development_evidence_ranking.csv",
        dtype={"sender_alias": str}
    )

    history = pd.read_csv(
        OUTPUT / "development_historical_payload.csv",
        dtype={"sender_alias": str}
    )

    keys = ["window_id", "sender_alias"]

    features = [
        "has_history",
        "previous_windows_count",
        "window_gap",
        "observation_gap_seconds",
        "distinct_payloads",
        "payload_diversity"
    ]

    result = evidence.merge(
        history[keys + features],
        on=keys,
        how="outer",
        indicator=True,
        validate="one_to_one"
    )

    assert result["_merge"].eq("both").all()

    result = result.drop(columns="_merge")

    assert len(result) == 26161

    assert "attacker" not in result.columns
    assert "sender_id" not in result.columns

    assert set(result["split"]) == {
        "Train", "Validation"
    }

    assert result["payload_diversity"].between(
        0, 1
    ).all()

    for split in config["development_splits"]:

        part = result[result["split"] == split]

        print(f"\n===== {split.upper()} V2 =====")

        print("Candidates:", len(part))

        print(
            "Candidates with history:",
            part["has_history"].sum()
        )

        print(
            "Local supported:",
            part["local_supported"].sum()
        )

        print(
            "Central supported:",
            part["central_supported"].sum()
        )

        print(
            "Mean payload diversity:",
            round(part["payload_diversity"].mean(), 4)
        )

        print(
            "Median observation gap:",
            part["observation_gap_seconds"].median()
        )

    result.to_csv(
        OUTPUT / "development_v2_features.csv",
        index=False
    )

    print("\n===== FINAL SUMMARY =====")

    print("Total candidates:", len(result))
    print("Total windows:", result["window_id"].nunique())

    print("Feature alignment: PASSED")
    print("Ground truth isolation: PASSED")
    print("Test isolation: PASSED")
    print("V2 features saved successfully")


if __name__ == "__main__":
    main()
