
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "processed" / "role2"

df = pd.read_parquet(
    DATA / "four_class_train.parquet"
)

keys = ["split", "run", "messageID"]

unique = df.drop_duplicates(subset=keys)

print("===== TRAIN POPULATION AUDIT =====")

print("All receiver observations:", len(df))
print("Unique transmissions:", len(unique))

print(
    "Repeated observations:",
    len(df) - len(unique)
)

print("\n===== SCENARIO BREAKDOWN =====")

for scenario, group in df.groupby("scenario"):

    unique_group = group.drop_duplicates(
        subset=keys
    )

    print(f"\n{scenario}")
    print("Observations:", len(group))
    print("Unique transmissions:", len(unique_group))
    print(
        "Repeated observations:",
        len(group) - len(unique_group)
    )

    print(
        "Attacker distribution:",
        group["attacker"].value_counts().to_dict()
    )

    print(
        "Current class distribution:",
        group["class_id"].value_counts().to_dict()
    )

print("\n===== IDENTITY DIAGNOSTIC =====")

pairs = df[
    ["sender_id", "sender_alias"]
].drop_duplicates()

aliases_per_id = pairs.groupby(
    "sender_id"
)["sender_alias"].nunique()

ids_per_alias = pairs.groupby(
    "sender_alias"
)["sender_id"].nunique()

print("Unique sender IDs:", df["sender_id"].nunique())
print("Unique sender aliases:", df["sender_alias"].nunique())

print(
    "Sender IDs with multiple aliases:",
    int((aliases_per_id > 1).sum())
)

print(
    "Aliases associated with multiple sender IDs:",
    int((ids_per_alias > 1).sum())
)

print(
    "Receiver files:",
    df["receiver_file"].nunique()
)

print("\nAUDIT COMPLETED")
