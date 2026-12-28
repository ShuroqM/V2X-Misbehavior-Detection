import json
from pathlib import Path

dataset = Path("data")

for split in ["Train", "Validation", "Test"]:
    files = sorted((dataset / split).rglob("*.json"))
    print(f"{split}: {len(files)} files")

train_files = sorted((dataset / "Train").rglob("*.json"))

with open(train_files[0], "r", encoding="utf-8") as file:
    messages = json.load(file)

print("\nFile name:", train_files[0].name)
print("Number of messages:", len(messages))

print("\nFirst message:")
print(json.dumps(messages[0], indent=4))