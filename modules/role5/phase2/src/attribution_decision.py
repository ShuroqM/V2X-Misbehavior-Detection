
import pandas as pd

from development_loader import (
    load_config,
    OUTPUT
)


def make_decisions(df, mode):

    score_column = f"{mode}_score"

    decisions = []

    for window_id, group in df.groupby("window_id"):

        best_score = group[score_column].max()

        top = group[
            group[score_column] == best_score
        ]

        selected_alias = ""
        top_candidates = ""

        if best_score <= 0:

            status = "Abstain"
            supported_top_count = 0

        elif len(top) > 1:

            status = "Ambiguous"
            supported_top_count = len(top)

            top_candidates = ";".join(
                sorted(top["sender_alias"].astype(str))
            )

        else:

            status = "Selected"
            supported_top_count = 1

            selected_alias = str(
                top.iloc[0]["sender_alias"]
            )

            top_candidates = selected_alias

        decisions.append({
            "split": group.iloc[0]["split"],
            "window_id": window_id,
            "mode": mode,
            "candidate_count": len(group),
            "best_score": best_score,
            "top_candidate_count": supported_top_count,
            "top_candidates": top_candidates,
            "selected_alias": selected_alias,
            "status": status
        })

    return pd.DataFrame(decisions)


def main():

    config = load_config()

    assert config["test_enabled"] is False

    df = pd.read_csv(
        OUTPUT / "development_evidence_ranking.csv",
        dtype={"sender_alias": str}
    )

    assert "attacker" not in df.columns
    assert "sender_id" not in df.columns
    assert "Test" not in df["split"].unique()

    local = make_decisions(df, "local")

    central = make_decisions(df, "central")

    result = pd.concat(
        [local, central],
        ignore_index=True
    )

    assert len(local) == 7412
    assert len(central) == 7412

    assert not result.duplicated(
        ["window_id", "mode"]
    ).any()

    selected = result["status"] == "Selected"

    assert (
        result.loc[selected, "best_score"] > 0
    ).all()

    assert (
        result.loc[selected, "top_candidate_count"] == 1
    ).all()

    assert result.loc[
        ~selected, "selected_alias"
    ].eq("").all()

    result.to_csv(
        OUTPUT / "development_attribution_decisions.csv",
        index=False
    )

    for split in config["development_splits"]:

        for mode in ["local", "central"]:

            part = result[
                (result["split"] == split)
                &
                (result["mode"] == mode)
            ]

            print(
                f"\n===== {split.upper()} "
                f"{mode.upper()} ====="
            )

            print("Total windows:", len(part))

            for status in [
                "Selected",
                "Ambiguous",
                "Abstain"
            ]:

                count = (
                    part["status"] == status
                ).sum()

                percentage = (
                    count / len(part) * 100
                )

                print(
                    f"{status}: {count} "
                    f"({percentage:.2f}%)"
                )

    print("\n===== FINAL SUMMARY =====")
    print("Total decision rows:", len(result))
    print("Decision validation: PASSED")
    print("Ground truth isolation: PASSED")
    print("Test isolation: PASSED")
    print("Decisions saved successfully")


if __name__ == "__main__":
    main()
