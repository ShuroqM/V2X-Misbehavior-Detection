import json
from pathlib import Path

dataset = Path("data")

for split in ["Train", "Validation", "Test"]:

    files = sorted((dataset / split).rglob("*.json"))

    total = 0
    benign = 0
    attack = 0

    for path in files:

        with open(path, "r", encoding="utf-8") as file:
            messages = json.load(file)

        for message in messages:

            total += 1

            if message["attacker"] == 0:
                benign += 1

            elif message["attacker"] == 1:
                attack += 1

    print(f"\n{split}")
    print("Files:", len(files))
    print("Total messages:", total)
    print("Benign messages:", benign)
    print("Attack messages:", attack)