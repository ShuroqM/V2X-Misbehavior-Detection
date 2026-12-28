
import pandas as pd

from development_loader import (
    load_config,
    load_split,
    OUTPUT
)


def check_identity(df, split):

    alias_mapping = (
        df.groupby(["run", "sender_alias"])["sender_id"]
        .nunique()
    )

    sender_mapping = (
        df.groupby(["run", "sender_id"])["sender_alias"]
        .nunique()
    )

    message_aliases = (
        df.groupby(["run", "messageID"])["sender_alias"]
        .nunique()
    )

    message_senders = (
        df.groupby(["run", "messageID"])["sender_id"]
        .nunique()
    )

    duplicate_observations = df.duplicated(
        [
            "run",
            "receiver_file",
            "messageID",
            "sender_alias",
            "rcvTime"
        ]
    ).sum()

    result = {
        "split": split,

        "observations": len(df),

        "unique_aliases": len(alias_mapping),

        "unique_sender_ids": len(sender_mapping),

        "unique_message_ids": len(message_aliases),

        "aliases_with_multiple_sender_ids":
            int((alias_mapping > 1).sum()),

        "sender_ids_with_multiple_aliases":
            int((sender_mapping > 1).sum()),

        "message_ids_with_multiple_aliases":
            int((message_aliases > 1).sum()),

        "message_ids_with_multiple_sender_ids":
            int((message_senders > 1).sum()),

        "duplicate_observations":
            int(duplicate_observations)
    }

    return result


def main():

    config = load_config()

    assert config["test_enabled"] is False

    results = []

    for split in config["development_splits"]:

        df = load_split(split)

        result = check_identity(df, split)

        results.append(result)

        print(f"\n===== {split.upper()} IDENTITY DIAGNOSTIC =====")

        for key, value in result.items():

            if key != "split":
                print(f"{key}: {value}")

    summary = pd.DataFrame(results)

    assert "Test" not in summary["split"].unique()

    summary.to_csv(
        OUTPUT / "development_identity_diagnostic.csv",
        index=False
    )

    print("\n===== FINAL SUMMARY =====")
    print("Analyzed splits:", len(summary))
    print("Test isolation: PASSED")
    print("Identity diagnostic saved successfully")


if __name__ == "__main__":
    main()
