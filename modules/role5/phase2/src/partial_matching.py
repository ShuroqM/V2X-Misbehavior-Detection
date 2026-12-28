
import json
import pandas as pd

from development_loader import load_config, load_split, OUTPUT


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


def signature(row):
    return json.dumps(
        row.tolist(),
        sort_keys=True,
        separators=(",", ":"),
        default=str
    )


def analyze_groups(data, fields, mode):

    part = data.copy()

    part["signature"] = part[fields].apply(
        signature,
        axis=1
    )

    keys = ["split", "run", "window_id", "signature"]

    if mode == "local":
        keys.append("receiver_file")

    groups = (
        part.groupby(keys)
        .agg(
            messages=("messageID", "nunique"),
            aliases=("sender_alias", "nunique")
        )
        .reset_index()
    )

    repeated = groups[groups["messages"] > 1]

    return {
        "groups": len(groups),
        "repeated_groups": len(repeated),
        "multi_alias_groups": int(
            (repeated["aliases"] > 1).sum()
        ),
        "supported_windows": repeated["window_id"].nunique()
    }


def analyze_split(df, window_ns):

    data = df.drop(
        columns=["attacker", "sender_id"],
        errors="ignore"
    ).copy()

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

    feature_sets = {
        "exact_9_fields": FIELDS,
        "partial_4_fields": [
            "sender_pos",
            "sender_spd",
            "sender_acl",
            "sender_hed"
        ]
    }

    results = []

    for mode in ["local", "central"]:

        for method, fields in feature_sets.items():

            result = analyze_groups(
                data,
                fields,
                mode
            )

            result["split"] = data["split"].iloc[0]
            result["mode"] = mode
            result["method"] = method
            result["total_windows"] = data["window_id"].nunique()

            result["window_coverage"] = (
                result["supported_windows"]
                / result["total_windows"]
            )

            results.append(result)

    return results


def main():

    config = load_config()

    assert config["test_enabled"] is False
    assert config["windowing_convention"] == "audit"

    results = []

    for split in config["development_splits"]:

        df = load_split(split)

        results.extend(
            analyze_split(
                df,
                config["window_duration_ns"]
            )
        )

    final = pd.DataFrame(results)

    assert len(final) == 8
    assert "Test" not in final["split"].unique()

    assert final["window_coverage"].between(0, 1).all()

    assert (
        final["multi_alias_groups"]
        <= final["repeated_groups"]
    ).all()

    assert (
        final["supported_windows"]
        <= final["total_windows"]
    ).all()

    for (split, mode), part in final.groupby(["split", "mode"]):

        exact = part[
            part["method"] == "exact_9_fields"
        ].iloc[0]

        partial = part[
            part["method"] == "partial_4_fields"
        ].iloc[0]

        assert (
            partial["supported_windows"]
            >= exact["supported_windows"]
        )

    final.to_csv(
        OUTPUT / "development_partial_matching.csv",
        index=False
    )

    display = final.copy()

    display["window_coverage"] = display[
        "window_coverage"
    ].map(lambda x: f"{x:.2%}")

    print("\n===== PARTIAL MATCHING EVALUATION =====")

    print(display.to_string(index=False))

    print("\nMatching consistency: PASSED")
    print("Test isolation: PASSED")
    print("Partial matching summary saved successfully")


if __name__ == "__main__":
    main()
