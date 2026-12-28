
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

from time_aware_evaluation import time_aware_candidates
from baseline_evaluation import build_ground_truth


def rank_candidates(data, predictions, mode):

    counts = (
        data.groupby(["window_id", "sender_alias"])
        ["messageID"]
        .nunique()
        .to_dict()
    )

    rows = []
    selected = {}

    for window in data["window_id"].unique():

        candidates = predictions.get(window, set())

        scores = {
            alias: counts.get((window, alias), 0)
            for alias in candidates
        }

        if not scores:
            top = set()
            status = "Abstain"

        else:

            best = max(scores.values())

            top = {
                alias for alias, score in scores.items()
                if score == best
            }

            if len(top) == 1:
                status = "Selected"
                selected[window] = top
            else:
                status = "Ambiguous"

        rows.append({
            "window_id": window,
            "mode": mode,
            "candidate_count": len(candidates),
            "top_candidate_count": len(top),
            "top_candidates": ";".join(sorted(top)),
            "status": status
        })

    return selected, pd.DataFrame(rows)


def main():

    config = load_config()

    assert config["test_enabled"] is False
    assert config["windowing_convention"] == "audit"

    summaries = []
    decisions = []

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

        for mode in ["local", "central"]:

            candidates = time_aware_candidates(
                data, mode
            )

            selected, ranking = rank_candidates(
                data,
                candidates,
                mode
            )

            ranking["split"] = split

            result = evaluate(
                data,
                truth,
                selected,
                split,
                mode
            )

            summary = summarize(result)

            summary["selection_rate"] = (
                ranking["status"].eq("Selected").mean()
            )

            summary["ranking_ambiguity_rate"] = (
                ranking["status"].eq("Ambiguous").mean()
            )

            summary["no_evidence_rate"] = (
                ranking["status"].eq("Abstain").mean()
            )

            summaries.append(summary)
            decisions.append(ranking)

            print(f"\n===== {split.upper()} {mode.upper()} =====")

            print(ranking["status"].value_counts())

            for metric in [
                "precision",
                "recall",
                "f1",
                "exact_match",
                "selection_rate",
                "ranking_ambiguity_rate",
                "false_candidate_rate"
            ]:

                print(f"{metric}: {summary[metric]:.2%}")

    final = pd.concat(decisions, ignore_index=True)
    evaluation = pd.DataFrame(summaries)

    assert len(final) == 14824
    assert len(evaluation) == 4

    assert "Test" not in final["split"].unique()

    assert (
        final["top_candidate_count"]
        <= final["candidate_count"]
    ).all()

    final.to_csv(
        OUTPUT / "development_final_ranking.csv",
        index=False
    )

    evaluation.to_csv(
        OUTPUT / "development_final_ranking_evaluation.csv",
        index=False
    )

    print("\n===== FINAL SUMMARY =====")
    print("Ranking decisions:", len(final))
    print("Candidate consistency: PASSED")
    print("Test isolation: PASSED")
    print("Ranking evaluation saved successfully")


if __name__ == "__main__":
    main()
