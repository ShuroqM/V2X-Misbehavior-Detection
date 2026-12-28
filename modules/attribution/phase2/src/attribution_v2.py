
import json
import pandas as pd

from development_loader import (
    load_config,
    load_split,
    OUTPUT
)

from baseline_evaluation import build_ground_truth


FIELDS = [
    "sender_pos",
    "sender_pos_noise",
    "sender_spd",
    "sender_spd_noise",
    "sender_acl",
    "sender_acl_noise",
    "sender_hed",
    "sender_hed_noise",
    "sender_driversProfile"
]


def prepare_data(df, window_ns):

    data = df.drop(
        columns=["attacker", "sender_id"],
        errors="ignore"
    ).copy()

    data["sender_alias"] = data["sender_alias"].astype(str)

    start = data.groupby(
        ["split", "run"]
    )["rcvTime"].transform("min")

    data["window_index"] = (
        (data["rcvTime"] - start) // window_ns
    ).astype(int)

    data["window_id"] = (
        data["split"] + "/" +
        data["run"] + "/audit/" +
        data["window_index"].astype(str)
    )

    data["signature"] = data[FIELDS].apply(
        lambda row: json.dumps(
            row.tolist(),
            sort_keys=True,
            separators=(",", ":"),
            default=str
        ),
        axis=1
    )

    return data


def candidate_sets(data, mode):

    keys = ["split", "run", "window_id", "signature"]

    if mode == "local":
        keys.append("receiver_file")

    result = {}

    for _, group in data.groupby(keys, sort=False):

        if group["messageID"].nunique() < 2:
            continue

        aliases = set(group["sender_alias"])

        if len(aliases) < 2:
            continue

        window = group["window_id"].iloc[0]

        result.setdefault(window, set()).update(aliases)

    return result


def evaluate(data, truth, predictions, split, mode):

    results = []

    for window, actual in truth.items():

        actual = set(map(str, actual))

        predicted = predictions.get(window, set())

        tp = len(predicted & actual)
        fp = len(predicted - actual)
        fn = len(actual - predicted)

        precision = tp / len(predicted) if predicted else 0

        recall = tp / len(actual) if actual else 0

        denominator = 2 * tp + fp + fn

        f1 = 2 * tp / denominator if denominator else 0

        results.append({
            "split": split,
            "mode": mode,
            "window_id": window,
            "attack_window": bool(actual),
            "predicted_count": len(predicted),
            "actual_count": len(actual),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "exact_match": predicted == actual,
            "abstain": not predicted,
            "ambiguous": len(predicted) > 1
        })

    return pd.DataFrame(results)


def summarize(result):

    attack = result[result["attack_window"]]
    normal = result[~result["attack_window"]]

    supported = result[result["predicted_count"] > 0]

    tp = result["tp"].sum()
    fp = result["fp"].sum()

    return {
        "split": result["split"].iloc[0],
        "mode": result["mode"].iloc[0],
        "total_windows": len(result),
        "attack_windows": len(attack),
        "precision": attack["precision"].mean(),
        "recall": attack["recall"].mean(),
        "f1": attack["f1"].mean(),
        "exact_match": attack["exact_match"].mean(),
        "attack_coverage": 1 - attack["abstain"].mean(),
        "abstention_rate": result["abstain"].mean(),
        "ambiguity_rate": result["ambiguous"].mean(),
        "normal_window_evidence_rate":
            (normal["predicted_count"] > 0).mean(),
        "mean_supported_candidate_size":
            supported["predicted_count"].mean(),
        "false_candidate_rate":
            fp / (tp + fp) if tp + fp else float("nan")
    }


def main():

    config = load_config()

    assert config["test_enabled"] is False
    assert config["windowing_convention"] == "audit"

    frames = []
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

            predictions = candidate_sets(data, mode)

            result = evaluate(
                data,
                truth,
                predictions,
                split,
                mode
            )

            frames.append(result)

            summary = summarize(result)

            summaries.append(summary)

            print(f"\n===== {split.upper()} {mode.upper()} =====")

            for key, value in summary.items():

                if key in ["split", "mode"]:
                    continue

                if key in ["total_windows", "attack_windows"]:
                    print(f"{key}: {value}")

                elif key == "mean_supported_candidate_size":
                    print(f"{key}: {value:.2f}")

                else:
                    print(f"{key}: {value:.2%}")

    details = pd.concat(frames, ignore_index=True)

    summary = pd.DataFrame(summaries)

    assert len(details) == 14824
    assert len(summary) == 4

    assert "Test" not in details["split"].unique()

    assert (
        details["tp"] + details["fp"]
        == details["predicted_count"]
    ).all()

    assert (
        details["tp"] + details["fn"]
        == details["actual_count"]
    ).all()

    details.to_csv(
        OUTPUT / "development_v2_details.csv",
        index=False
    )

    summary.to_csv(
        OUTPUT / "development_v2_evaluation.csv",
        index=False
    )

    print("\n===== FINAL SUMMARY =====")

    print("Evaluation rows:", len(details))
    print("Candidate consistency: PASSED")
    print("Ground truth feature isolation: PASSED")
    print("Test isolation: PASSED")
    print("Evaluation saved successfully")


if __name__ == "__main__":
    main()
