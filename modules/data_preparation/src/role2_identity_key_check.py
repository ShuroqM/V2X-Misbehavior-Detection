
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_parquet(
    ROOT / "processed" / "role2" /
    "four_class_train.parquet"
)

current_key = ["split", "run", "messageID"]

print("===== CURRENT IDENTITY KEY =====")

groups = df.groupby(current_key).agg(
    observations=("messageID", "size"),
    senders=("sender_id", "nunique"),
    send_times=("sendTime", "nunique"),
    receivers=("receiver_id_node", "nunique"),
    distance_min=("distance", "min"),
    distance_max=("distance", "max")
)

print("Unique groups:", len(groups))

sender_conflicts = groups["senders"] > 1
time_conflicts = groups["send_times"] > 1

print(
    "Groups with multiple senders:",
    int(sender_conflicts.sum())
)

print(
    "Groups with multiple send times:",
    int(time_conflicts.sum())
)

print(
    "Groups with multiple receivers:",
    int((groups["receivers"] > 1).sum())
)

print("\n===== CANDIDATE IDENTITY KEY =====")

candidate_key = [
    "split",
    "run",
    "sender_id",
    "messageID"
]

candidate = df.groupby(candidate_key).agg(
    observations=("messageID", "size"),
    send_times=("sendTime", "nunique")
)

print("Candidate unique transmissions:", len(candidate))

print(
    "Candidate groups with multiple send times:",
    int((candidate["send_times"] > 1).sum())
)

print("\n===== DISTANCE ANALYSIS =====")

print(
    "Max receivers per transmission:",
    int(groups["receivers"].max())
)

print(
    "Average receivers per transmission:",
    round(groups["receivers"].mean(), 3)
)

print("\n===== CONCLUSION =====")

if sender_conflicts.any():
    print("Current key merges different senders.")
elif time_conflicts.any():
    print("Current key merges different transmission times.")
elif (candidate["send_times"] > 1).any():
    print("Candidate key needs further investigation.")
else:
    print("Both identity checks passed.")
