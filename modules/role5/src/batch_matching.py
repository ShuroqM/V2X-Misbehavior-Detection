import json
import csv
from pathlib import Path

# Load the selected 100 messages
with open("outputs/attribution_sample.csv", encoding="utf-8") as file:
    samples = list(csv.DictReader(file))

# Load receiver logs
dataset = {}

for split in ["Train", "Validation", "Test"]:

    dataset[split] = {}

    files = sorted(Path("data", split).rglob("*.json"))

    for path in files:

        run = str(path.parent.relative_to(Path("data", split)))

        with open(path, encoding="utf-8") as file:
            messages = json.load(file)

        dataset[split][(run, path.name)] = messages

    print(split, ":", len(dataset[split]), "files loaded")

print("\nSelected messages:", len(samples))
print("Dataset loaded successfully")

selected_messages = []

for sample in samples:

    split = sample["split"]
    run = sample["run"]
    message_id = sample["messageID"]

    receiver_files = sample["receiver_files"].split(";")

    for receiver_file in receiver_files:

        messages = dataset[split][(run, receiver_file)]

        for message in messages:

            if str(message["messageID"]) == message_id:

                selected_messages.append({
                    "split": split,
                    "run": run,
                    "receiver_file": receiver_file,
                    "message": message
                })

print("\nUnique sampled transmissions:", len(samples))
print("Selected observations:", len(selected_messages))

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

grouped_messages = {}

for observation in selected_messages:

    key = (
        observation["split"],
        observation["run"],
        observation["message"]["messageID"]
    )

    grouped_messages.setdefault(key, []).append(observation)

print("\nGrouped transmissions:", len(grouped_messages))

assert len(grouped_messages) == 100

results = []
evidence = []

for key, observations in grouped_messages.items():

    split, run, replay_id = key
    replay = observations[0]["message"]
    signature = get_signature(replay)

    local_matches = set()
    centralized_matches = {}

    for observation in observations:

        receiver_file = observation["receiver_file"]
        replay_time = observation["message"]["rcvTime"]

        for (candidate_run, filename), messages in dataset[split].items():

            if candidate_run != run:
                continue

            for candidate in messages:

                source_id = candidate["messageID"]

                if source_id == replay_id:
                    continue

                time_diff = replay_time - candidate["rcvTime"]

                if 0 <= time_diff <= 5_000_000_000:

                    if get_signature(candidate) == signature:

                        if source_id not in centralized_matches:

                            centralized_matches[source_id] = {
                                "source_alias": candidate["sender_alias"],
                                "source_sender_id": candidate["sender_id"],
                                "source_label": candidate["attacker"],
                                "source_files": set(),
                                "local_files": set(),
                                "time_differences": [],
                                "distance_match": (
                                    replay["sender"].get("distance_to_road_edge")
                                    ==
                                    candidate["sender"].get("distance_to_road_edge")
                                )
                            }

                        match = centralized_matches[source_id]

                        match["source_files"].add(filename)

                        match["time_differences"].append(
                            time_diff / 1_000_000_000
                        )

                        if filename == receiver_file:

                            local_matches.add(source_id)
                            match["local_files"].add(filename)

    count = len(centralized_matches)

    if count == 0:
        status = "Unmatched"
    elif count == 1:
        status = "Unique Match"
    else:
        status = "Ambiguous"

    results.append({
        "replay_id": replay_id,
        "local_count": len(local_matches),
        "centralized_count": count
    })

    common = {
        "split": split,
        "run": run,
        "replay_id": replay_id,
        "replay_alias": replay["sender_alias"],
        "replay_sender_id": replay["sender_id"],
        "replay_files": ";".join(sorted({
            obs["receiver_file"] for obs in observations
        })),
        "candidate_count": count,
        "status": status
    }

    if count == 0:

        evidence.append({
            **common,
            "local_match": False,
            "centralized_match": False
        })

    else:

        for source_id, match in centralized_matches.items():

            evidence.append({
                **common,
                "source_id": source_id,
                "source_alias": match["source_alias"],
                "source_sender_id": match["source_sender_id"],
                "source_label": match["source_label"],
                "source_files": ";".join(sorted(match["source_files"])),
                "local_files": ";".join(sorted(match["local_files"])),
                "time_difference_min": min(match["time_differences"]),
                "time_difference_max": max(match["time_differences"]),
                "payload_match": True,
                "distance_match": match["distance_match"],
                "local_match": source_id in local_matches,
                "centralized_match": True
            })

columns = [
    "split",
    "run",
    "replay_id",
    "replay_alias",
    "replay_sender_id",
    "replay_files",
    "source_id",
    "source_alias",
    "source_sender_id",
    "source_label",
    "source_files",
    "local_files",
    "time_difference_min",
    "time_difference_max",
    "payload_match",
    "distance_match",
    "local_match",
    "centralized_match",
    "candidate_count",
    "status"
]

with open("outputs/source_match_evidence.csv",
          "w", newline="", encoding="utf-8") as file:

    writer = csv.DictWriter(file, fieldnames=columns)
    writer.writeheader()
    writer.writerows(evidence)

print("\nBatch Matching Completed")

print("Analyzed messages:", len(results))

print("Local matched:", sum(
    r["local_count"] > 0 for r in results
))

print("Centralized matched:", sum(
    r["centralized_count"] > 0 for r in results
))

print("Centralized only:", sum(
    r["local_count"] == 0 and r["centralized_count"] > 0
    for r in results
))

print("Unmatched:", sum(
    r["centralized_count"] == 0 for r in results
))

print("Ambiguous:", sum(
    r["centralized_count"] > 1 for r in results
))

print("\nEvidence rows:", len(evidence))
print("Evidence CSV saved successfully")