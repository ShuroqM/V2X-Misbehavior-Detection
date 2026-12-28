"""Writes fake handoff files in the assumed layouts, so the whole chain can run without real data.
The numbers mean nothing. Only the plumbing is being tested."""
import csv
import json
import os

import numpy as np

from feature_names import GRAPH_STAT_NAMES
from pipeline import sha256_file

CLASSES = (0, 3)


def write_split(root, split, n_seq, seed, windows_per_seq=10):
    rng = np.random.default_rng(seed)
    y = np.array(CLASSES)[np.arange(n_seq) % len(CLASSES)]
    # every sequence gets its own ten graphs, so splits and sequences never share ids
    graph_ids = [[f"{split}_g{s:04d}_{w}" for w in range(windows_per_seq)] for s in range(n_seq)]
    with open(os.path.join(root, f"{split}_stats.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(("graph_id",) + GRAPH_STAT_NAMES)
        for s in range(n_seq):
            for g in graph_ids[s]:
                w.writerow([g] + list(rng.normal(size=34) + (y[s] == 3) * 1.5))
    seq_ids = [f"{split}_s{s:04d}" for s in range(n_seq)]
    with open(os.path.join(root, f"{split}_index.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sequence_id", "split", "label"] + [f"graph_id_{i:02d}" for i in range(10)])
        for s in range(n_seq):
            w.writerow([seq_ids[s], split, y[s]] + graph_ids[s])
    emb = rng.normal(size=(n_seq, 128)) + (y[:, None] == 3) * 0.5
    np.savez(os.path.join(root, f"{split}_emb.npz"), sequence_ids=np.array(seq_ids), embeddings=emb)
    return {k: os.path.join(root, f"{split}_{v}") for k, v in
            (("index", "index.csv"), ("stats", "stats.csv"), ("embeddings", "emb.npz"))}


def make_all(root, n=(60, 30, 30)):
    os.makedirs(root, exist_ok=True)
    files = {s: write_split(root, s, k, i) for i, (s, k) in enumerate(zip(("train", "validation", "test"), n))}
    man = os.path.join(root, "test_handoff_manifest.json")
    with open(man, "w") as f:
        json.dump({"file": "test_emb.npz", "sha256": sha256_file(files["test"]["embeddings"]),
                   "n_sequences": n[2]}, f)
    return {"seed": 2022, "class_scope": list(CLASSES), "stats_scaling": "none", "n_estimators": 50,
            "leaf_candidates": [1, 3, 5], "files": files, "test_handoff_manifest": man}


def make_all_role3(root, n=(60, 30, 30)):
    """Same fake data, but in the layout of Moaz's real outputs:
    one sequences_kept.csv for all splits (capitalised split names, window_ids as a tuple)
    and one sequence_stats_34.npz (key `stats`, [K,10,34], row-aligned with the CSV)."""
    os.makedirs(root, exist_ok=True)
    names = {"train": "Train", "validation": "Validation", "test": "Test"}
    rows, stats, files = [], [], {}
    for i, (s, k) in enumerate(zip(("train", "validation", "test"), n)):
        rng = np.random.default_rng(10 + i)
        y = np.array(CLASSES)[np.arange(k) % len(CLASSES)]
        ids = [f"{names[s]}|run1|{j}" for j in range(k)]
        for j in range(k):
            wins = tuple(f"{names[s]}|run1|{j + w}|w" for w in range(10))
            rows.append({"sequence_id": ids[j], "split": names[s], "label": "x", "label_id": int(y[j]),
                         "window_ids": repr(wins)})
            stats.append(rng.normal(size=(10, 34)) + (y[j] == 3) * 1.5)
        emb = rng.normal(size=(k, 128)) + (y[:, None] == 3) * 0.5
        np.savez(os.path.join(root, f"{s}_emb.npz"), sequence_ids=np.array(ids), embeddings=emb)
        files[s] = {"embeddings": os.path.join(root, f"{s}_emb.npz")}
    # NB: windows of neighbouring sequences share ids inside a split, as in real stride-1 data
    seq_csv, stats_npz = os.path.join(root, "sequences_kept.csv"), os.path.join(root, "sequence_stats_34.npz")
    with open(seq_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    np.savez(stats_npz, stats=np.stack(stats))
    for s in files:
        files[s].update(sequences=seq_csv, sequence_stats=stats_npz)
    man = os.path.join(root, "test_handoff_manifest.json")
    with open(man, "w") as f:
        json.dump({"file": "test_emb.npz", "sha256": sha256_file(files["test"]["embeddings"]),
                   "n_sequences": n[2]}, f)
    return {"seed": 2022, "class_scope": list(CLASSES), "stats_scaling": "as_delivered_by_role3",
            "n_estimators": 50, "leaf_candidates": [1, 3], "files": files, "test_handoff_manifest": man}
