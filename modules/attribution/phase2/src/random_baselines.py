
import math
import pandas as pd

from development_loader import (
    load_config,
    load_split,
    OUTPUT
)

from baseline_evaluation import build_ground_truth


def calculate_baselines(candidates, truth):

    rows = []

    for window_id, group in candidates.groupby("window_id"):

        actual = truth[window_id]

        aliases = set(
            group["sender_alias"].astype(str)
        )

        n = len(aliases)
        k = len(actual)

        assert actual.issubset(aliases)
        assert 0 <= k <= n

        # Evaluate attack windows only
        if k == 0:
            continue

        one_precision = k / n
        one_recall = 1 / n

        one_f1 = (
            2 * k / (n * (k + 1))
        )

        one_exact = (
            1 / n if k == 1 else 0
        )

        k_precision = k / n
        k_recall = k / n
        k_f1 = k / n

        k_exact = 1 / math.comb(n, k)

        rows.append({
            "window_id": window_id,
            "candidate_count": n,
            "attacker_count": k,

            "random_one_precision": one_precision,
            "random_one_recall": one_recall,
            "random_one_f1": one_f1,
            "random_one_exact_match": one_exact,

            "random_k_precision": k_precision,
            "random_k_recall": k_recall,
            "random_k_f1": k_f1,
            "random_k_exact_match": k_exact
        })

    return pd.DataFrame(rows)


def main():

    config = load_config()

    assert config["test_enabled"] is False
    assert config["windowing_convention"] == "audit"

    candidates = pd.read_csv(
        OUTPUT / "development_candidates.csv",
        dtype={"sender_alias": str}
    )

    assert "Test" not in candidates["split"].unique()

    assert not candidates.duplicated(
        ["window_id", "sender_alias"]
    ).any()

    details = []
    summaries = []

    for split in config["development_splits"]:

        df = load_split(split)

        truth = build_ground_truth(
            df,
            config["window_duration_ns"]
        )

        part = candidates[
            candidates["split"] == split
        ]

        assert set(part["window_id"]) == set(truth)

        result = calculate_baselines(
            part,
            truth
        )

        result["split"] = split

        details.append(result)

        expected_attack_windows = sum(
            bool(actual)
            for actual in truth.values()
        )

        assert len(result) == expected_attack_windows

        summary = {
            "split": split,
            "attack_windows": len(result)
        }

        metric_columns = [
            column
            for column in result.columns
            if column.startswith("random_")
        ]

        for column in metric_columns:

            assert result[column].between(0, 1).all()

            summary[column] = result[column].mean()

        summaries.append(summary)

        print(f"\n===== {split.upper()} RANDOM BASELINES =====")

        print("Attack windows:", len(result))

        for column in metric_columns:

            print(
                f"{column}: "
                f"{summary[column] * 100:.2f}%"
            )

    details_df = pd.concat(
        details,
        ignore_index=True
    )

    summary_df = pd.DataFrame(summaries)

    details_df.to_csv(
        OUTPUT / "development_random_details.csv",
        index=False
    )

    summary_df.to_csv(
        OUTPUT / "development_random_baselines.csv",
        index=False
    )

    print("\n===== FINAL SUMMARY =====")

    print(
        "Total attack windows:",
        len(details_df)
    )

    print("Candidate alignment: PASSED")
    print("Probability validation: PASSED")
    print("Test isolation: PASSED")
    print("Random baselines saved successfully")


if __name__ == "__main__":
    main()
