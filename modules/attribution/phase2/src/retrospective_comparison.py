
import pandas as pd

from development_loader import load_config, OUTPUT


def main():

    config = load_config()

    assert config["test_enabled"] is False

    baseline = pd.read_csv(
        OUTPUT / "development_comparative_evaluation.csv"
    )

    historical = pd.read_csv(
        OUTPUT / "development_full_historical_evaluation.csv"
    )

    baseline["evaluation_type"] = "Within-window"

    baseline.loc[
        baseline["method"] == "random_one",
        "evaluation_type"
    ] = "Random baseline"

    baseline.loc[
        baseline["method"] == "random_k",
        "evaluation_type"
    ] = "Oracle baseline"

    baseline["future_evidence_used"] = False

    historical["method"] = (
        "Historical-" + historical["mode"]
    )

    historical["evaluation_type"] = (
        "Retrospective offline"
    )

    historical["future_evidence_used"] = True

    historical["coverage"] = historical["attack_coverage"]

    columns = [
        "split",
        "method",
        "evaluation_type",
        "attack_windows",
        "precision",
        "recall",
        "f1",
        "exact_match",
        "coverage",
        "future_evidence_used"
    ]

    final = pd.concat(
        [
            baseline[columns],
            historical[columns]
        ],
        ignore_index=True
    )

    assert len(final) == 12
    assert "Test" not in final["split"].unique()

    for column in [
        "precision",
        "recall",
        "f1",
        "exact_match",
        "coverage"
    ]:
        assert final[column].between(0, 1).all()

    final.to_csv(
        OUTPUT / "development_final_comparison.csv",
        index=False
    )

    display = final.copy()

    for column in [
        "precision",
        "recall",
        "f1",
        "exact_match",
        "coverage"
    ]:
        display[column] = display[column].map(
            lambda x: f"{x:.2%}"
        )

    print("\n===== DEVELOPMENT COMPARISON =====")
    print(display.to_string(index=False))

    print("\n===== FINAL CHECK =====")
    print("Comparison rows:", len(final))
    print("Evaluation types documented: PASSED")
    print("Test exclusion: PASSED")
    print("Comparison saved successfully")


if __name__ == "__main__":
    main()
