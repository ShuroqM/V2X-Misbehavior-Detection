
import json
import math
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "outputs"

OUTPUT.mkdir(exist_ok=True)

WINDOW_NS = 1_000_000_000

SPLITS = ["Train", "Validation", "Test"]

SCENARIO_REFERENCE_NS = {
    "Train": 3600 * WINDOW_NS,
    "Validation": 12600 * WINDOW_NS,
    "Test": 7200 * WINDOW_NS
}


def load_data():

    rows = []

    for split in SPLITS:

        split_path = DATA / split

        for file in sorted(split_path.rglob("*.json")):

            run = file.parent.relative_to(
                split_path
            ).as_posix()

            with open(file, encoding="utf-8") as f:
                messages = json.load(f)

            for msg in messages:

                rows.append({
                    "split": split,
                    "run": run,
                    "rcvTime": msg["rcvTime"],
                    "sender_alias": msg["sender_alias"],
                    "attacker": msg["attacker"]
                })

    return pd.DataFrame(rows)


def analyze_windows(df, mode):

    results = []

    for (split, run), group in df.groupby(
        ["split", "run"]
    ):

        group = group.copy()

        if mode == "audit":
            t0 = int(group["rcvTime"].min())

        elif mode == "paper":
            t0 = SCENARIO_REFERENCE_NS[split]

        else:
            raise ValueError("Invalid mode")

        group["window_index"] = (
            (group["rcvTime"] - t0) // WINDOW_NS
        )

        assert group["window_index"].ge(0).all()

        for index, window in group.groupby(
            "window_index", sort=True
        ):

            aliases = set(window["sender_alias"])

            attack_aliases = set(
                window.loc[
                    window["attacker"] == 1,
                    "sender_alias"
                ]
            )

            n = len(aliases)
            k = len(attack_aliases)

            assert 0 <= k <= n

            results.append({
                "split": split,
                "run": run,
                "mode": mode,
                "window_id": (
                    f"{split}/{run}/{mode}/{index}"
                ),
                "window_index": index,
                "reference_ns": t0,
                "window_start_ns": t0 + index * WINDOW_NS,
                "window_end_ns": t0 + (index + 1) * WINDOW_NS,
                "message_count": len(window),
                "n": n,
                "k": k,
                "attack_window": k > 0,
                "random_one_precision": k / n if k else None,
                "random_one_recall": 1 / n if k else None,
                "random_k_precision": k / n if k else None,
                "random_k_recall": k / n if k else None,
                "random_k_exact_match": (
                    1 / math.comb(n, k) if k else None
                )
            })

    return pd.DataFrame(results)


def save_results(windows, mode):

    eligible = windows[
        windows["attack_window"]
    ].copy()

    distribution = pd.crosstab(
        eligible["n"],
        eligible["k"]
    )

    windows.to_csv(
        OUTPUT / f"window_analysis_{mode}.csv",
        index=False
    )

    distribution.to_csv(
        OUTPUT / f"nk_distribution_{mode}.csv"
    )

    summary = {
        "mode": mode,
        "observations": windows["message_count"].sum(),
        "total_windows": len(windows),
        "attack_windows": len(eligible),
        "normal_windows": len(windows) - len(eligible),
        "random_one_precision": (
            eligible["random_one_precision"].mean()
        ),
        "random_one_recall": (
            eligible["random_one_recall"].mean()
        ),
        "random_k_precision": (
            eligible["random_k_precision"].mean()
        ),
        "random_k_recall": (
            eligible["random_k_recall"].mean()
        ),
        "random_k_exact_match": (
            eligible["random_k_exact_match"].mean()
        )
    }

    print(f"\n===== {mode.upper()} MODE =====")

    for key, value in summary.items():

        if key.startswith("random"):
            print(f"{key}: {value:.2%}")
        else:
            print(f"{key}: {value}")

    return summary


def main():

    df = load_data()

    print("Total observations:", len(df))

    assert len(df) == 99937

    summaries = []

    expected = {
        "audit": (12600, 5394),
        "paper": (12519, 5395)
    }

    for mode in ["audit", "paper"]:

        windows = analyze_windows(df, mode)

        assert windows["window_id"].is_unique

        assert windows["message_count"].sum() == len(df)

        expected_windows, expected_attacks = expected[mode]

        assert len(windows) == expected_windows

        assert windows["attack_window"].sum() == expected_attacks

        summaries.append(save_results(windows, mode))

    comparison = pd.DataFrame(summaries)

    comparison.to_csv(
        OUTPUT / "baseline_comparison.csv",
        index=False
    )

    print("\nALL WINDOWING CHECKS PASSED")


if __name__ == "__main__":
    main()
