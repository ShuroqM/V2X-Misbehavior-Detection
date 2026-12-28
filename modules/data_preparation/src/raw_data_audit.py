import json
from pathlib import Path
from collections import Counter
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "processed" / "role2"

SPLITS = ["Train", "Validation", "Test"]

FIELDS = [
    "pos",
    "pos_noise",
    "spd",
    "spd_noise",
    "acl",
    "acl_noise",
    "hed",
    "hed_noise"
]


def audit_split(folder, split):
    files = sorted((folder / split).rglob("*.json"))

    total = 0
    labels = Counter()
    missing = Counter()
    types = Counter()

    for file in files:
        with open(file, encoding="utf-8") as f:
            messages = json.load(f)

        for message in messages:
            total += 1

            labels[message.get("attacker", "MISSING")] += 1

            for field in ["sendTime", "rcvTime",
                          "sender_alias", "messageID"]:
                value = message.get(field)
                types[f"{field}_{type(value).__name__}"] += 1

            for side in ["sender", "receiver"]:
                state = message.get(side, {})

                for field in FIELDS:
                    if state.get(field) is None:
                        missing[f"{side}_{field}"] += 1

    result = {
        "scenario": folder.name,
        "split": split,
        "files": len(files),
        "observations": total,
        "attacker_0": labels[0],
        "attacker_1": labels[1],
        "attacker_missing": labels["MISSING"],
        "attacker_other": sum(
            count for label, count in labels.items()
            if label not in [0, 1, "MISSING"]
        )
    }

    for side in ["sender", "receiver"]:
        for field in FIELDS:
            key = f"{side}_{field}"
            result[f"missing_{key}"] = missing[key]

    result.update(types)

    return result


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    results = []

    for folder in sorted(DATA.glob("InTAS*")):
        if not folder.is_dir():
            continue

        for split in SPLITS:
            result = audit_split(folder, split)
            results.append(result)

            print(
                folder.name,
                split,
                result["observations"]
            )

    df = pd.DataFrame(results).fillna(0)

    output_file = OUTPUT / "raw_data_audit.csv"
    df.to_csv(output_file, index=False)

    columns = [
        "scenario",
        "split",
        "observations",
        "attacker_0",
        "attacker_1",
        "attacker_missing",
        "attacker_other",
        "missing_sender_acl",
        "missing_receiver_acl"
    ]

    print("\n===== DATA AUDIT =====")
    print(df[columns].to_string(index=False))

    print("\nTotal observations:", df["observations"].sum())
    print("Saved:", output_file)


if __name__ == "__main__":
    main()