import json
import random
import csv
from pathlib import Path

dataset = Path("data")
random.seed(42)

sample_sizes = {
    "Train": 40,
    "Validation": 17,
    "Test": 43
}

all_samples = []

for split, size in sample_sizes.items():

    unique_attacks = set()
    receivers = {}

    files = sorted((dataset / split).rglob("*.json"))

    for path in files:

        run = str(path.parent.relative_to(dataset / split))

        with open(path, "r", encoding="utf-8") as file:
            messages = json.load(file)

        for message in messages:

            if message["attacker"] == 1:

                key = (split, run, message["messageID"])

                unique_attacks.add(key)

                receivers.setdefault(key, set()).add(path.name)

    candidates = sorted(unique_attacks)

    samples = random.sample(candidates, size)

    for key in samples:
        all_samples.append([
            *key,
            ";".join(sorted(receivers[key])),
            42,
            len(candidates),
            size
        ])

    print(f"{split}: {len(samples)} selected from {len(candidates)}")

with open("outputs/attribution_sample.csv", "w",
          newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow([
        "split",
        "run",
        "messageID",
        "receiver_files",
        "seed",
        "candidate_count",
        "sample_size"
    ])

    writer.writerows(all_samples)

print("\nTotal selected:", len(all_samples))
print("CSV saved successfully")