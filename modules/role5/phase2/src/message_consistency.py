
import json
import pandas as pd

from development_loader import (
    load_config,
    load_split,
    OUTPUT
)

from historical_exact_matching import PAYLOAD_FIELDS


def main():

    config = load_config()

    assert config["test_enabled"] is False

    results = []

    for split in config["development_splits"]:

        df = load_split(split)

        df["signature"] = df[PAYLOAD_FIELDS].apply(
            lambda row: json.dumps(
                row.tolist(),
                sort_keys=True,
                default=str
            ),
            axis=1
        )

        grouped = (
            df.groupby(["run", "messageID"])
            .agg(
                observations=("messageID", "size"),
                aliases=("sender_alias", "nunique"),
                send_times=("sendTime", "nunique"),
                payloads=("signature", "nunique")
            )
            .reset_index()
        )

        result = {
            "split": split,
            "unique_messages": len(grouped),
            "multiple_observations": int(
                (grouped["observations"] > 1).sum()
            ),
            "alias_conflicts": int(
                (grouped["aliases"] > 1).sum()
            ),
            "send_time_conflicts": int(
                (grouped["send_times"] > 1).sum()
            ),
            "payload_conflicts": int(
                (grouped["payloads"] > 1).sum()
            )
        }

        results.append(result)

        print(f"\n===== {split.upper()} CONSISTENCY =====")

        for key, value in result.items():
            print(f"{key}: {value}")

    summary = pd.DataFrame(results)

    summary.to_csv(
        OUTPUT / "development_message_consistency.csv",
        index=False
    )

    assert "Test" not in summary["split"].unique()

    print("\n===== FINAL SUMMARY =====")
    print("Test isolation: PASSED")
    print("Message consistency audit completed")


if __name__ == "__main__":
    main()
