
import json
import pandas as pd

from development_loader import (
    load_config,
    load_split,
    OUTPUT
)

PAYLOAD_FIELDS = [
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


def payload_signature(row):
    return json.dumps(
        row.tolist(),
        sort_keys=True,
        separators=(",", ":"),
        default=str
    )


def analyze_split(df, window_ns):

    data = df.drop(
        columns=["attacker", "sender_id"],
        errors="ignore"
    ).copy()

    data["sender_alias"] = data["sender_alias"].astype(str)

    start_time = data.groupby(
        ["split", "run"]
    )["rcvTime"].transform("min")

    data["window_index"] = (
        (data["rcvTime"] - start_time) // window_ns
    ).astype(int)

    data["window_id"] = (
        data["split"] + "/" +
        data["run"] + "/audit/" +
        data["window_index"].astype(str)
    )

    data["signature"] = data[PAYLOAD_FIELDS].apply(
        payload_signature,
        axis=1
    )

    results = []

    for mode in ["local", "central"]:

        keys = ["split", "run", "signature"]

        if mode == "local":
            keys.append("receiver_file")

        summary = (
            data.groupby(keys)
            .agg(
                observations=("messageID", "size"),
                unique_messages=("messageID", "nunique"),
                unique_aliases=("sender_alias", "nunique"),
                observed_windows=("window_index", "nunique")
            )
            .reset_index()
        )

        summary["historical_repeat"] = (
            (summary["unique_messages"] > 1)
            & (summary["observed_windows"] > 1)
        )

        repeated = summary[
            summary["historical_repeat"]
        ]

        total = len(summary)

        results.append({
            "split": data["split"].iloc[0],
            "mode": mode,
            "payload_groups": total,
            "historical_repeat_groups": len(repeated),
            "repeat_group_rate": (
                len(repeated) / total if total else 0
            ),
            "multi_alias_repeat_groups": int(
                (repeated["unique_aliases"] > 1).sum()
            )
        })

    return results


def main():

    config = load_config()

    assert config["test_enabled"] is False
    assert config["windowing_convention"] == "audit"

    results = []

    for split in config["development_splits"]:

        df = load_split(split)

        split_results = analyze_split(
            df,
            config["window_duration_ns"]
        )

        results.extend(split_results)

        for result in split_results:

            print(
                f"\n===== {split.upper()} "
                f"{result['mode'].upper()} "
                f"HISTORICAL EVIDENCE ====="
            )

            for key, value in result.items():

                if key == "repeat_group_rate":
                    print(f"{key}: {value:.2%}")

                elif key not in ["split", "mode"]:
                    print(f"{key}: {value}")

    final = pd.DataFrame(results)

    assert len(final) == 4
    assert "Test" not in final["split"].unique()

    assert (
        final["historical_repeat_groups"]
        <= final["payload_groups"]
    ).all()

    assert final["repeat_group_rate"].between(0, 1).all()

    final.to_csv(
        OUTPUT / "development_historical_exact_summary.csv",
        index=False
    )

    print("\n===== FINAL SUMMARY =====")
    print("Historical evidence validation: PASSED")
    print("Test isolation: PASSED")
    print("Historical summary saved successfully")


if __name__ == "__main__":
    main()
