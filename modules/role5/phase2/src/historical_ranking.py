
from pathlib import Path
import pandas as pd

from development_loader import load_config, OUTPUT


ROOT = Path(__file__).resolve().parents[2]


def to_bool(series):
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "1.0", "yes"])
    )


def main():

    config = load_config()

    assert config["test_enabled"] is False

    evidence = pd.read_csv(
        ROOT / "outputs" / "source_match_evidence.csv"
    )

    evidence = evidence[
        evidence["split"].isin(
            config["development_splits"]
        )
    ].copy()

    evidence["local_match"] = to_bool(
        evidence["local_match"]
    )

    evidence["centralized_match"] = to_bool(
        evidence["centralized_match"]
    )

    results = []

    keys = ["split", "run", "replay_id"]

    for key, group in evidence.groupby(keys):

        split, run, replay_id = key

        for mode, column in [
            ("local", "local_match"),
            ("central", "centralized_match")
        ]:

            matched = group[group[column]]

            candidates = matched["source_alias"].dropna().unique()

            count = len(candidates)

            if count == 0:
                status = "Abstain"

            elif count == 1:
                status = "Unique Candidate"

            else:
                status = "Ambiguous"

            results.append({
                "split": split,
                "run": run,
                "replay_id": replay_id,
                "mode": mode,
                "candidate_count": count,
                "status": status
            })

    result = pd.DataFrame(results)

    assert "Test" not in result["split"].unique()

    assert len(result) == 114

    summary = (
        result.groupby(["split", "mode", "status"])
        .size()
        .reset_index(name="count")
    )

    result.to_csv(
        OUTPUT / "development_historical_decisions.csv",
        index=False
    )

    summary.to_csv(
        OUTPUT / "development_historical_decision_summary.csv",
        index=False
    )

    print("\n===== HISTORICAL DECISIONS =====")

    print(summary.to_string(index=False))

    print("\n===== FINAL CHECK =====")
    print("Decision records:", len(result))
    print("Test exclusion: PASSED")
    print("Historical decision analysis saved successfully")


if __name__ == "__main__":
    main()
