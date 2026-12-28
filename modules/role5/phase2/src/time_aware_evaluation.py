
import pandas as pd

from development_loader import (
    load_config,
    load_split,
    OUTPUT
)

from attribution_v2 import (
    prepare_data,
    evaluate,
    summarize
)

from baseline_evaluation import build_ground_truth


def time_aware_candidates(data, mode):

    keys = ["split", "run"]

    if mode == "local":
        keys.append("receiver_file")

    predictions = {}

    for _, group in data.groupby(keys, sort=False):

        history = {}

        for window, part in group.groupby(
            "window_index", sort=True
        ):

            window_id = part["window_id"].iloc[0]

            supported = set()

            for signature, current in part.groupby(
                "signature", sort=False
            ):

                previous = history.get(signature, set())

                current_messages = set(
                    zip(
                        current["messageID"],
                        current["sender_alias"]
                    )
                )

                available = previous | current_messages

                message_ids = {
                    message_id
                    for message_id, alias in available
                }

                aliases = {
                    alias
                    for message_id, alias in available
                }

                if len(message_ids) > 1 and len(aliases) > 1:

                    supported.update(
                        current["sender_alias"]
                    )

                history[signature] = available

            if supported:

                predictions.setdefault(
                    window_id, set()
                ).update(supported)

    return predictions


def main():

    config = load_config()

    assert config["test_enabled"] is False
    assert config["windowing_convention"] == "audit"

    details = []
    summaries = []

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

            predictions = time_aware_candidates(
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

            details.append(result)
            summaries.append(summary)

            print(
                f"\n===== {split.upper()} "
                f"{mode.upper()} TIME-AWARE ====="
            )

            for key, value in summary.items():

                if key in ["split", "mode"]:
                    continue

                if key in [
                    "total_windows",
                    "attack_windows"
                ]:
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

    final_summary["future_windows_used"] = False

    final_details.to_csv(
        OUTPUT / "development_time_aware_details.csv",
        index=False
    )

    final_summary.to_csv(
        OUTPUT / "development_time_aware_evaluation.csv",
        index=False
    )

    print("\n===== FINAL SUMMARY =====")
    print("Evaluation rows:", len(final_details))
    print("Candidate consistency: PASSED")
    print("Chronological window processing: COMPLETED")
    print("Test isolation: PASSED")
    print("Time-aware evaluation saved successfully")


if __name__ == "__main__":
    main()
