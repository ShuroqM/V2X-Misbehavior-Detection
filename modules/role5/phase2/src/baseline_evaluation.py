
import pandas as pd

from development_loader import (
    load_config,
    load_split,
    OUTPUT
)


def build_ground_truth(df, window_ns):

    df = df[[
        "split",
        "run",
        "rcvTime",
        "sender_alias",
        "attacker"
    ]].copy()

    df["reference_ns"] = (
        df.groupby(["split", "run"])["rcvTime"]
        .transform("min")
    )

    df["window_index"] = (
        (df["rcvTime"] - df["reference_ns"])
        // window_ns
    )

    df["window_id"] = (
        df["split"] + "/" +
        df["run"] + "/audit/" +
        df["window_index"].astype(str)
    )

    df["sender_alias"] = (
        df["sender_alias"].astype(str)
    )

    truth = {}

    for window_id, group in df.groupby("window_id"):

        attackers = set(
            group.loc[
                group["attacker"] == 1,
                "sender_alias"
            ]
        )

        truth[window_id] = attackers

    return truth


def safe_divide(a, b):

    return a / b if b else None


def evaluate(decisions, truth, split, mode):

    tp = 0
    fp = 0
    fn = 0

    exact_matches = 0
    selected_windows = 0
    correct_selections = 0
    false_selections = 0
    attack_windows = 0
    ambiguous_windows = 0
    abstain_windows = 0

    for row in decisions.itertuples(index=False):

        actual = truth[row.window_id]

        predicted = set()

        if row.status == "Selected":

            predicted = {str(row.selected_alias)}
            selected_windows += 1

            if predicted.issubset(actual):
                correct_selections += 1
            else:
                false_selections += 1

        elif row.status == "Ambiguous":

            ambiguous_windows += 1

        else:

            abstain_windows += 1

        if actual:
            attack_windows += 1

        tp += len(predicted & actual)
        fp += len(predicted - actual)
        fn += len(actual - predicted)

        if predicted == actual:
            exact_matches += 1

    total = len(decisions)

    return {
        "split": split,
        "mode": mode,
        "total_windows": total,
        "attack_windows": attack_windows,
        "normal_windows": total - attack_windows,
        "selected_windows": selected_windows,
        "ambiguous_windows": ambiguous_windows,
        "abstain_windows": abstain_windows,
        "correct_selections": correct_selections,
        "false_selections": false_selections,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "precision": safe_divide(tp, tp + fp),
        "recall": safe_divide(tp, tp + fn),
        "f1": safe_divide(2 * tp, 2 * tp + fp + fn),
        "selection_accuracy": safe_divide(
            correct_selections,
            selected_windows
        ),
        "false_attribution_rate": safe_divide(
            false_selections,
            selected_windows
        ),
        "selection_rate": safe_divide(
            selected_windows, total
        ),
        "ambiguity_rate": safe_divide(
            ambiguous_windows, total
        ),
        "abstention_rate": safe_divide(
            abstain_windows, total
        ),
        "exact_set_match": safe_divide(
            exact_matches, total
        )
    }


def main():

    config = load_config()

    assert config["test_enabled"] is False
    assert config["windowing_convention"] == "audit"

    decisions = pd.read_csv(
        OUTPUT / "development_attribution_decisions.csv",
        dtype={"selected_alias": str},
        keep_default_na=False
    )

    assert "Test" not in decisions["split"].unique()

    results = []

    for split in config["development_splits"]:

        df = load_split(split)

        truth = build_ground_truth(
            df,
            config["window_duration_ns"]
        )

        for mode in ["local", "central"]:

            part = decisions[
                (decisions["split"] == split)
                &
                (decisions["mode"] == mode)
            ]

            assert set(part["window_id"]) == set(truth)

            assert not part["window_id"].duplicated().any()

            metrics = evaluate(
                part,
                truth,
                split,
                mode
            )

            results.append(metrics)

            print(
                f"\n===== {split.upper()} "
                f"{mode.upper()} EVALUATION ====="
            )

            for key, value in metrics.items():

                if key in ["split", "mode"]:
                    continue

                if value is None:

                    print(f"{key}: Undefined")

                elif isinstance(value, float):

                    print(f"{key}: {value:.4f}")

                else:

                    print(f"{key}: {value}")

    result = pd.DataFrame(results)

    result.to_csv(
        OUTPUT / "development_baseline_evaluation.csv",
        index=False
    )

    print("\n===== FINAL SUMMARY =====")
    print("Evaluation experiments:", len(result))
    print("Ground truth alignment: PASSED")
    print("Test isolation: PASSED")
    print("Evaluation saved successfully")


if __name__ == "__main__":
    main()
