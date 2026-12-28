
import pandas as pd

from development_loader import OUTPUT, load_config


def main():

    config = load_config()

    assert config["test_enabled"] is False

    quality = pd.read_csv(
        OUTPUT / "development_evidence_quality.csv"
    )

    random_results = pd.read_csv(
        OUTPUT / "development_random_baselines.csv"
    )

    results = []

    for split in config["development_splits"]:

        random_row = random_results[
            random_results["split"] == split
        ].iloc[0]

        for mode in ["local", "central"]:

            part = quality[
                (quality["split"] == split)
                & (quality["mode"] == mode)
                & quality["attack_window"]
            ].copy()

            assert len(part) == random_row["attack_windows"]

            part["precision"] = (
                part["correct_candidates"]
                / part["top_candidate_count"].replace(0, float("nan"))
            ).fillna(0)

            part["recall"] = (
                part["correct_candidates"]
                / part["actual_count"]
            )

            part["f1"] = (
                2 * part["correct_candidates"]
                / (
                    part["top_candidate_count"]
                    + part["actual_count"]
                )
            )

            part["exact_match"] = (
                (part["correct_candidates"] == part["actual_count"])
                & (part["incorrect_candidates"] == 0)
            )

            results.append({
                "split": split,
                "method": f"V1-{mode}-candidate-set",
                "attack_windows": len(part),
                "precision": part["precision"].mean(),
                "recall": part["recall"].mean(),
                "f1": part["f1"].mean(),
                "exact_match": part["exact_match"].mean(),
                "coverage": part["evidence_available"].mean()
            })

        for method in ["random_one", "random_k"]:

            results.append({
                "split": split,
                "method": method,
                "attack_windows": random_row["attack_windows"],
                "precision": random_row[f"{method}_precision"],
                "recall": random_row[f"{method}_recall"],
                "f1": random_row[f"{method}_f1"],
                "exact_match": random_row[f"{method}_exact_match"],
                "coverage": 1.0
            })

    final = pd.DataFrame(results)

    assert len(final) == 8

    assert "Test" not in final["split"].unique()

    metrics = [
        "precision",
        "recall",
        "f1",
        "exact_match",
        "coverage"
    ]

    for column in metrics:
        assert final[column].between(0, 1).all()

    final.to_csv(
        OUTPUT / "development_comparative_evaluation.csv",
        index=False
    )

    display = final.copy()

    for column in metrics:

        display[column] = display[column].map(
            lambda value: f"{value:.2%}"
        )

    print("\n===== COMPARATIVE EVALUATION =====")

    print(display.to_string(index=False))

    print("\nMetric consistency: PASSED")
    print("Test isolation: PASSED")
    print("Comparative evaluation saved successfully")


if __name__ == "__main__":
    main()
