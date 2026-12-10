import json
from pathlib import Path

dataset = Path("data")

for split in ["Train", "Validation", "Test"]:

    unique_attacks = set()
    attack_observations = 0

    files = sorted((dataset / split).rglob("*.json"))

    for path in files:

        run = path.parent.relative_to(dataset / split)

        with open(path, "r", encoding="utf-8") as file:
            messages = json.load(file)

        for message in messages:

            if message["attacker"] == 1:

                attack_observations += 1

                key = (split, str(run), message["messageID"])

                unique_attacks.add(key)

    print(f"\n{split}")
    print("Attack observations:", attack_observations)
    print("Unique attacks:", len(unique_attacks))