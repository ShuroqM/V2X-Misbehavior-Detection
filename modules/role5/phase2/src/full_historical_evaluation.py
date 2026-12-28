
import pandas as pd

from development_loader import (
    load_config,
    load_split,
    OUTPUT
)

from attribution_v2 import prepare_data, evaluate, summarize
from baseline_evaluation import build_ground_truth


def historical_candidates(data, mode):

    keys = ["split", "run", "signature"]

    if mode == "local":
        keys.append("receiver_file")

    predictions = {}

    for _, group in data.groupby(keys, sort=False):

        if group["messageID"].nunique() < 2:
            continue

        if group["sender_alias"].nunique() < 2:
            continue

        if group["window_index"].nunique() < 2:
            continue

        for window, part in group.groupby("window_id"):

            aliases = set(part["sender_alias"])

            predictions.setdefault(window, set()).update(
                aliases
            )

    return predictions


def main():

    config = load_config()

    assert config["test_enabled"] is False
    assert config["windowing_convention"] == "audit"

    summaries = []
    details = []

    for split in config["development_splits"]:

        df = load_split(split)

        truth = build_ground_truth(
            df,
            config["window_duration_ns"]
        )

        data = prepare_data(
            df,
            config["window_duration_ns"]
        )

        assert "attacker" not in data.columns
        assert "sender_id" not in data.columns

        assert set(data["window_id"]) == set(truth)

        for mode in ["local", "central"]:

            predictions = historical_candidates(
                data,
                mode
            )

            result = evaluate(
                data,
                truth,
                predictions,
                split,
                mode
            )

            summary = summarize(result)

            summaries.append(summary)
            details.append(result)

            print(
                f"\n===== {split.upper()} "
                f"{mode.upper()} HISTORICAL ====="
            )

            for key, value in summary.items():

                if key in ["split", "mode"]:
                    continue

                if key in ["total_windows", "attack_windows"]:
                    print(f"{key}: {value}")

                elif key == "mean_supported_candidate_size":
                    print(f"{key}: {value:.2f}")

                else:
                    print(f"{key}: {value:.2%}")

    final_details = pd.concat(
        details,
        ignore_index=True
    )

    final_summary = pd.DataFrame(summaries)

    assert len(final_details) == 14824
    assert len(final_summary) == 4

    assert "Test" not in final_details["split"].unique()

    assert (
        final_details["tp"] + final_details["fp"]
        == final_details["predicted_count"]
    ).all()

    assert (
        final_details["tp"] + final_details["fn"]
        == final_details["actual_count"]
    ).all()

    final_details.to_csv(
        OUTPUT / "development_full_historical_details.csv",
        index=False
    )

    final_summary.to_csv(
        OUTPUT / "development_full_historical_evaluation.csv",
        index=False
    )

    print("\n===== FINAL SUMMARY =====")
    print("Evaluation rows:", len(final_details))
    print("Candidate consistency: PASSED")
    print("Test isolation: PASSED")
    print("Historical evaluation saved successfully")


if __name__ == "__main__":
    main()
