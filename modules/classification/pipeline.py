"""Shared helpers for develop.py and final_test.py: config, hashing, loading one split."""
import hashlib
import json
import os
import platform
from dataclasses import dataclass

import numpy as np
import sklearn

from alignment import AlignmentError, check_disjoint
from feature_names import CLASS_NAMES
from physical_branch import (SequenceIndex, GraphStats, aligned_embeddings,
                             fit_stats_scaler, physical_170, load_role3)
from temporal_features import temporal_features_batch
from bagged_trees import fuse_features

CONTRACT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "descriptor_contract.json")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def read_json(path):
    with open(path) as f:
        return json.load(f)


def contract_hash(contract):
    """Hash of what the contract says, not of its approval status."""
    return sha256_json({k: contract[k] for k in ("descriptors", "std_ddof", "channels_per_descriptor")})


def versions():
    return {"python": platform.python_version(), "numpy": np.__version__,
            "scikit-learn": sklearn.__version__}


@dataclass
class Split:
    name: str
    sequence_ids: list
    graph_ids: np.ndarray
    y: np.ndarray
    physical: np.ndarray      # [n,170]
    fused: np.ndarray         # [n,298]


ROLE3_SCALING = "as_delivered_by_role3"


def scaler_request(scaling, train_files):
    """Turn the config's stats_scaling into what load_split expects, and refuse mismatches."""
    role3 = "sequences" in train_files
    if role3 and scaling != ROLE3_SCALING:
        raise ValueError(f"Graph Construction output files already carry his second scaling; set stats_scaling to {ROLE3_SCALING!r}")
    if not role3 and scaling not in ("none", "train_fit"):
        raise ValueError("stats_scaling must be 'none' or 'train_fit' with index/stats files")
    return "fit" if scaling == "train_fit" else None


def load_split(name, files, class_scope, stats_scaler=None):
    """Build the 170-D and 298-D matrices for one split with every ID check on.

    files is either {"index","stats","embeddings"} (assumed layout) or
    {"sequences","sequence_stats","embeddings"} (Moaz's real outputs).
    """
    scaler = stats_scaler
    if "sequences" in files:
        index, seq = load_role3(files["sequences"], files["sequence_stats"], name)
    else:
        index = SequenceIndex.from_csv(files["index"], name)
        stats = GraphStats.from_csv(files["stats"])
        if scaler == "fit":                       # only ever requested for Train
            scaler = fit_stats_scaler(index, stats)
        seq = None
    bad = sorted(set(index.labels.tolist()) - set(class_scope))
    if bad:
        raise AlignmentError(f"{name}: labels {bad} are outside the class scope {list(class_scope)}")
    if seq is not None:
        phys = temporal_features_batch(seq)
    else:
        phys = physical_170(index, stats, scaler)
    emb = aligned_embeddings(index, files["embeddings"])
    return Split(name, index.sequence_ids, index.graph_ids, index.labels, phys,
                 fuse_features(emb, phys)), scaler


def check_splits_isolated(splits):
    check_disjoint({s.name: s.sequence_ids for s in splits}, "sequence ids across splits")
    check_disjoint({s.name: s.graph_ids.ravel().tolist() for s in splits}, "graph ids across splits")


def class_label(i):
    return CLASS_NAMES[i]
