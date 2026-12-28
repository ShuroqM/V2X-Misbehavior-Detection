
import json
import math
import csv
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "processed" / "role2"

SPLITS = ["Train", "Validation", "Test"]

FIELDS = [
    "spd",
    "spd_noise",
    "acl",
    "acl_noise",
    "hed",
    "hed_noise"
]

results = []

for scenario in sorted(DATA.glob("InTAS*")):
    if not scenario.is_dir():
        continue

    for split in SPLITS:
        split_path = scenario / split

        if not split_path.exists():
            continue

        files = list(split_path.rglob("*.json"))
        total = 0
        counters = {}

        for side in ["sender", "receiver"]:
            for field in FIELDS:
                counters[(side, field)] = Counter()

        for file in files:
            with open(file, encoding="utf-8") as f:
                messages = json.load(f)

            for message in messages:
                total += 1

                for side in ["sender", "receiver"]:
                    state = message.get(side) or {}

                    for field in FIELDS:
                        value = state.get(field)
                        c = counters[(side, field)]

                        if value is None:
                            c["missing"] += 1
                            continue

                        if isinstance(value, str) and not value.strip():
                            c["empty"] += 1
                            continue

                        try:
                            number = float(value)
                        except (ValueError, TypeError):
                            c["non_numeric"] += 1
                            continue

                        if not math.isfinite(number):
                            c["non_finite"] += 1

        for (side, field), counts in counters.items():
            results.append({
                "scenario": scenario.name,
                "split": split,
                "observations": total,
                "side": side,
                "field": field,
                "missing": counts["missing"],
                "empty": counts["empty"],
                "non_numeric": counts["non_numeric"],
                "non_finite": counts["non_finite"]
            })

        print(f"{scenario.name} | {split} | {total} messages")

OUTPUT.mkdir(parents=True, exist_ok=True)

output_file = OUTPUT / "raw_value_audit.csv"

with open(output_file, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("\n===== VALUE AUDIT =====")

issues = [
    r for r in results
    if any(r[k] > 0 for k in [
        "missing", "empty", "non_numeric", "non_finite"
    ])
]

if issues:
    for r in issues:
        print(
            r["scenario"], r["split"],
            r["side"], r["field"],
            "Missing:", r["missing"],
            "Empty:", r["empty"],
            "Non-numeric:", r["non_numeric"],
            "Non-finite:", r["non_finite"]
        )
else:
    print("No invalid values found.")

print("\nSaved:", output_file)
