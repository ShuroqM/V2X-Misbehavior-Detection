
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

    splits = config["development_splits"]

    sample = pd.read_csv(
        ROOT / "outputs" / "attribution_sample.csv"
    )

    evidence = pd.read_csv(
        ROOT / "outputs" / "source_match_evidence.csv"
    )

    sample = sample[sample["split"].isin(splits)].copy()

    evidence = evidence[
        evidence["split"].isin(splits)
    ].copy()

    evidence["local_match"] = to_bool(
        evidence["local_match"]
    )

    evidence["centralized_match"] = to_bool(
        evidence["centralized_match"]
    )

    keys = ["split", "run", "replay_id"]

    grouped = (
        evidence.groupby(keys)
        .agg(
            local_matched=("local_match", "max"),
            central_matched=("centralized_match", "max"),
            candidate_count=("candidate_count", "max")
        )
        .reset_index()
    )

    sample = sample.rename(
        columns={"messageID": "replay_id"}
    )

    result = sample[keys].merge(
        grouped,
        on=keys,
        how="left",
        validate="one_to_one"
    )

    result["missing_evidence_record"] = (
        result["central_matched"].isna()
    )

    result["local_matched"] = (
        result["local_matched"].eq(True)
    )

    result["central_matched"] = (
        result["central_matched"].eq(True)
    )

    result["candidate_count"] = (
        result["candidate_count"].fillna(0)
    )

    result["central_only"] = (
        result["central_matched"]
        & ~result["local_matched"]
    )

    result["unmatched"] = (
        ~result["central_matched"]
        & ~result["missing_evidence_record"]
    )

    result["ambiguous"] = (
        result["central_matched"]
        & (result["candidate_count"] > 1)
    )

    summaries = []

    for split in splits:

        part = result[result["split"] == split]

        total = len(part)

        summary = {
            "split": split,
            "sample_size": total,
            "local_matched": int(
                part["local_matched"].sum()
            ),
            "central_matched": int(
                part["central_matched"].sum()
            ),
            "central_only": int(
                part["central_only"].sum()
            ),
            "unmatched": int(
                part["unmatched"].sum()
            ),
            "ambiguous": int(
                part["ambiguous"].sum()
            ),
            "missing_records": int(
                part["missing_evidence_record"].sum()
            )
        }

        summary["local_coverage"] = (
            summary["local_matched"] / total
        )

        summary["central_coverage"] = (
            summary["central_matched"] / total
        )

        summaries.append(summary)

        print(f"\n===== {split.upper()} PILOT ANALYSIS =====")

        for key, value in summary.items():

            if key.endswith("coverage"):
                print(f"{key}: {value:.2%}")
            else:
                print(f"{key}: {value}")

    assert len(result) == 57

    assert "Test" not in result["split"].unique()

    result.to_csv(
        OUTPUT / "development_pilot_analysis.csv",
        index=False
    )

    pd.DataFrame(summaries).to_csv(
        OUTPUT / "development_pilot_summary.csv",
        index=False
    )

    print("\n===== FINAL SUMMARY =====")
    print("Development samples:", len(result))
    print("Test records excluded: PASSED")
    print("Pilot analysis saved successfully")


if __name__ == "__main__":
    main()
