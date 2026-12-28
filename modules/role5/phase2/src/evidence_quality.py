
import pandas as pd

from development_loader import (
    load_config,
    load_split,
    OUTPUT
)

from baseline_evaluation import build_ground_truth


def evaluate_evidence(decisions, truth):

    results = []

    for row in decisions.itertuples(index=False):

        actual = truth[row.window_id]

        candidates = set()

        if row.top_candidates:
            candidates = set(
                row.top_candidates.split(";")
            )

        correct = candidates & actual

        incorrect = candidates - actual

        results.append({
            "split": row.split,
            "window_id": row.window_id,
            "mode": row.mode,
            "attack_window": bool(actual),
            "evidence_available": bool(candidates),
            "actual_count": len(actual),
            "top_candidate_count": len(candidates),
            "correct_candidates": len(correct),
            "incorrect_candidates": len(incorrect),
            "contains_true_attacker": bool(correct),
            "contains_all_attackers": (
                bool(actual)
                and actual.issubset(candidates)
            )
        })

    return pd.DataFrame(results)


def summarize(df):

    attack = df[df["attack_window"]]

    normal = df[~df["attack_window"]]

    supported = attack[
        attack["evidence_available"]
    ]

    print("Attack windows:", len(attack))

    print("Normal windows:", len(normal))

    print(
        "Attack windows with evidence:",
        len(supported)
    )

    print(
        "Normal windows with evidence:",
        normal["evidence_available"].sum()
    )

    print(
        "Windows containing true attacker:",
        attack["contains_true_attacker"].sum()
    )

    print(
        "Windows containing all attackers:",
        attack["contains_all_attackers"].sum()
    )

    if len(attack):

        coverage = len(supported) / len(attack)

        hit_rate = (
            attack["contains_true_attacker"].mean()
        )

        print(f"Attack evidence coverage: {coverage:.2%}")

        print(f"Overall hit rate: {hit_rate:.2%}")

    if len(supported):

        conditional_hit = (
            supported["contains_true_attacker"].mean()
        )

        print(
            f"Supported-window hit rate: "
            f"{conditional_hit:.2%}"
        )

    if len(normal):

        false_evidence = (
            normal["evidence_available"].mean()
        )

        print(
            f"Normal-window evidence rate: "
            f"{false_evidence:.2%}"
        )


def main():

    config = load_config()

    assert config["test_enabled"] is False
    assert config["windowing_convention"] == "audit"

    decisions = pd.read_csv(
        OUTPUT / "development_attribution_decisions.csv",
        dtype={
            "top_candidates": str,
            "selected_alias": str
        },
        keep_default_na=False
    )

    frames = []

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

            result = evaluate_evidence(part, truth)

            frames.append(result)

            print(
                f"\n===== {split.upper()} "
                f"{mode.upper()} EVIDENCE QUALITY ====="
            )

            summarize(result)

    final = pd.concat(
        frames,
        ignore_index=True
    )

    assert len(final) == 14824

    assert "Test" not in final["split"].unique()

    assert (
        final["correct_candidates"]
        + final["incorrect_candidates"]
        == final["top_candidate_count"]
    ).all()

    final.to_csv(
        OUTPUT / "development_evidence_quality.csv",
        index=False
    )

    print("\n===== FINAL SUMMARY =====")

    print("Evaluation rows:", len(final))
    print("Evidence validation: PASSED")
    print("Test isolation: PASSED")
    print("Evidence quality saved successfully")


if __name__ == "__main__":
    main()
