"""Physical branch on Moaz's canonical sequence index: ten 34-D windows -> 170-D.

File layouts below are what I ASSUMED for the handoffs. If Moaz or Mariam export
something different, change only the three loaders here; the checks stay the same.

  sequence index (CSV, Moaz):   sequence_id, split, label, graph_id_00 ... graph_id_09
  graph statistics (CSV, Moaz): graph_id, then the 34 columns named in feature_names.GRAPH_STAT_NAMES
  sequence embeddings (NPZ, Mariam): sequence_ids [n] (str), embeddings [n,128]

Graph ids in graph_id_00..09 are in time order, oldest first.
"""
import ast
import csv
from dataclasses import dataclass

import numpy as np

from alignment import AlignmentError, check_ids, duplicates
from feature_names import GRAPH_STAT_NAMES, BILSTM_NAMES
from preprocessing import TrainScaler
from temporal_features import temporal_features_batch, N_WINDOWS, N_CHANNELS

GRAPH_COLS = [f"graph_id_{i:02d}" for i in range(N_WINDOWS)]


@dataclass
class SequenceIndex:
    sequence_ids: list
    labels: np.ndarray        # [n] class ids
    graph_ids: np.ndarray     # [n, 10] str
    split: str

    @classmethod
    def from_csv(cls, path, split):
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise AlignmentError(f"{path}: empty sequence index")
        need = ["sequence_id", "split", "label"] + GRAPH_COLS
        missing = [c for c in need if c not in rows[0]]
        if missing:
            raise AlignmentError(f"{path}: missing columns {missing}")
        splits = {r["split"] for r in rows}
        if splits != {split}:
            raise AlignmentError(f"{path}: expected only split {split!r}, found {sorted(splits)}")
        ids = [r["sequence_id"] for r in rows]
        d = duplicates(ids)
        if d:
            raise AlignmentError(f"{path}: duplicate sequence ids, e.g. {sorted(d)[:5]}")
        graphs = np.array([[r[c] for c in GRAPH_COLS] for r in rows], dtype=str)
        for sid, g in zip(ids, graphs):
            if len(set(g)) != N_WINDOWS:
                raise AlignmentError(f"sequence {sid}: repeated graph id inside one sequence")
        labels = np.array([int(r["label"]) for r in rows])
        return cls(ids, labels, graphs, split)


@dataclass
class GraphStats:
    graph_ids: list
    values: np.ndarray        # [g, 34]

    @classmethod
    def from_csv(cls, path):
        with open(path, newline="") as f:
            reader = csv.reader(f)
            header = next(reader)
            body = list(reader)
        if tuple(header) != ("graph_id",) + GRAPH_STAT_NAMES:
            raise AlignmentError(f"{path}: header is not graph_id + the 34 canonical names, in order")
        ids = [r[0] for r in body]
        d = duplicates(ids)
        if d:
            raise AlignmentError(f"{path}: duplicate graph ids, e.g. {sorted(d)[:5]}")
        vals = np.array([[float(v) for v in r[1:]] for r in body])
        if not np.isfinite(vals).all():
            raise ValueError(f"{path}: NaN/inf in graph statistics")
        return cls(ids, vals)


def load_role3(table_csv, stats_npz, split):
    """Moaz's real outputs: sequences_kept.csv (all splits) + sequence_stats_34.npz (key `stats`,
    [K,10,34], row-aligned with the CSV, already second-stage scaled by his StatScaler).

    His split names are capitalised (Train/Validation/Test); we compare case-insensitively.
    Returns (SequenceIndex for `split`, stats [n,10,34]).
    """
    with open(table_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise AlignmentError(f"{table_csv}: empty")
    missing = [c for c in ("sequence_id", "split", "label_id", "window_ids") if c not in rows[0]]
    if missing:
        raise AlignmentError(f"{table_csv}: missing columns {missing}")
    all_ids = [r["sequence_id"] for r in rows]
    d = duplicates(all_ids)
    if d:
        raise AlignmentError(f"{table_csv}: duplicate sequence ids, e.g. {sorted(d)[:5]}")
    stats = np.load(stats_npz, allow_pickle=False)["stats"]
    if stats.shape != (len(rows), N_WINDOWS, N_CHANNELS):
        raise AlignmentError(f"{stats_npz}: stats {stats.shape} not row-aligned with {len(rows)} sequences")
    keep = [i for i, r in enumerate(rows) if r["split"].strip().lower() == split.lower()]
    if not keep:
        raise AlignmentError(f"{table_csv}: no sequences for split {split!r}")
    graphs = []
    for i in keep:
        w = tuple(str(x) for x in ast.literal_eval(rows[i]["window_ids"]))
        if len(w) != N_WINDOWS or len(set(w)) != N_WINDOWS:
            raise AlignmentError(f"sequence {rows[i]['sequence_id']}: need {N_WINDOWS} distinct window ids")
        graphs.append(w)
    sub = np.asarray(stats[keep], float)
    if not np.isfinite(sub).all():
        raise ValueError(f"{stats_npz}: NaN/inf in sequence statistics for split {split!r}")
    idx = SequenceIndex([rows[i]["sequence_id"] for i in keep],
                        np.array([int(float(rows[i]["label_id"])) for i in keep]),
                        np.array(graphs, dtype=str), split)
    return idx, sub


def load_embeddings(path):
    z = np.load(path, allow_pickle=False)
    ids, emb = [str(i) for i in z["sequence_ids"]], np.asarray(z["embeddings"], float)
    if emb.ndim != 2 or emb.shape != (len(ids), len(BILSTM_NAMES)):
        raise AlignmentError(f"{path}: expected [{len(ids)},128] embeddings, got {emb.shape}")
    if not np.isfinite(emb).all():
        raise ValueError(f"{path}: NaN/inf in embeddings")
    return ids, emb


def fit_stats_scaler(index, stats):
    """Only for use if the Team Leader approves a second scaling of the 34 statistics
    (the authors' code does it, the task sheet says it needs approval). Fit on the
    unique graphs used by TRAIN sequences. Floor 1e-6 as in the authors' code."""
    lookup = {g: i for i, g in enumerate(stats.graph_ids)}
    used = sorted(set(index.graph_ids.ravel().tolist()))
    absent = [g for g in used if g not in lookup]
    if absent:
        raise AlignmentError(f"{len(absent)} graph ids missing from the statistics file, e.g. {absent[:5]}")
    return TrainScaler(floor=1e-6).fit(stats.values[[lookup[g] for g in used]], split="train")


def build_sequences(index, stats, scaler=None):
    """[n,10,34] built by graph-id lookup, in the index's order."""
    lookup = {g: i for i, g in enumerate(stats.graph_ids)}
    flat = index.graph_ids.ravel().tolist()
    absent = sorted({g for g in flat if g not in lookup})
    if absent:
        raise AlignmentError(f"{len(absent)} graph ids in the sequence index have no statistics, e.g. {absent[:5]}")
    x = stats.values[[lookup[g] for g in flat]]
    if scaler is not None:
        x = scaler.transform(x)
    return x.reshape(len(index.sequence_ids), N_WINDOWS, N_CHANNELS)


def physical_170(index, stats, scaler=None):
    return temporal_features_batch(build_sequences(index, stats, scaler))


def aligned_embeddings(index, embedding_path):
    """Mariam's 128-D rows, only if her sequence ids equal the canonical ones exactly."""
    ids, emb = load_embeddings(embedding_path)
    check_ids(index.sequence_ids, ids, "BiLSTM embedding sequence ids")
    return emb
