import json
import csv
from pathlib import Path

with open("outputs/attribution_sample.csv", encoding="utf-8") as file:
    samples = list(csv.DictReader(file))

sample = samples[1]

folder = Path("data") / sample["split"] / sample["run"]

receiver_file = sample["receiver_files"].split(";")[0]

with open(folder / receiver_file, encoding="utf-8") as file:
    messages = json.load(file)

message = None

for msg in messages:
    if str(msg["messageID"]) == sample["messageID"]:
        message = msg
        break

if message is None:
    raise ValueError("Selected message not found")

fields = [
    "pos",
    "pos_noise",
    "spd",
    "spd_noise",
    "acl",
    "acl_noise",
    "hed",
    "hed_noise",
    "driversProfile"
]

def get_signature(message):
    return tuple(message["sender"][field] for field in fields)

signature = get_signature(message)
replay_time = message["rcvTime"]

# Local Matching
local_matches = set()

for candidate in messages:

    time_diff = replay_time - candidate["rcvTime"]

    if candidate["messageID"] == message["messageID"]:
        continue

    if 0 < time_diff <= 5_000_000_000:

        if get_signature(candidate) == signature:
            local_matches.add(candidate["messageID"])

print("Replay Message:", message["messageID"])
print("Receiver:", receiver_file)

print("\nLocal Matching Results:")
print("Candidates found:", len(local_matches))

# Centralized Matching
centralized_matches = {}

files = sorted(folder.rglob("*.json"))

for path in files:

    with open(path, encoding="utf-8") as file:
        all_messages = json.load(file)

    for candidate in all_messages:

        time_diff = replay_time - candidate["rcvTime"]

        if candidate["messageID"] == message["messageID"]:
            continue

        if 0 < time_diff <= 5_000_000_000:

            if get_signature(candidate) == signature:

                mid = candidate["messageID"]

                centralized_matches.setdefault(mid, [])

                centralized_matches[mid].append({
                    "receiver": path.name,
                    "sender_alias": candidate["sender_alias"],
                    "time_difference": time_diff / 1_000_000_000
                })

print("\nCentralized Matching Results:")
print("Files searched:", len(files))
print("Unique candidates found:", len(centralized_matches))

for mid, observations in centralized_matches.items():

    print("\nOriginal candidate Message ID:", mid)

    for observation in observations:
        print("Receiver:", observation["receiver"])
        print("Sender Alias:", observation["sender_alias"])
        print("Time difference:", observation["time_difference"])