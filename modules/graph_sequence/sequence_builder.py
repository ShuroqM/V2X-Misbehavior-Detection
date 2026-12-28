"""Graph Construction sequence_builder: 10 consecutive valid graph windows -> one sequence (stride 1).

Boundaries that a sequence never crosses:
  * an invalid graph window (it is excluded from the graph statistics table);
  * a change of split, run or scenario (scenario is compared only when the table carries it);
  * a time step above 1.5 s between consecutive windows, or an index jump (a missing window).

Labels: labels.resolve_label over the 10 window labels. A sequence that contains two attack
classes is excluded and counted. Every kept or excluded sequence lists its 10 source window_ids.

Two counts are produced that do not share code:
  * expected_sequence_count: sum of max(L - 9, 0) over contiguous valid segments, computed with
    cumulative sums and never enumerating sequences;
  * build_sequences: enumerates every stride-1 position explicitly.
They must agree before label exclusion. The gap between the independent count and the kept
sequences must equal the number of label-excluded sequences, and the report states both checks.
"""
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd

from contracts import MAX_TIME_STEP_NS, N_STATS, SEQ_LEN, STRIDE
from labels import label_id, resolve_label

GRAPH_INDEX_NEEDED = ("window_id", "split", "run", "window_index", "window_start_ns", "valid", "label")

SEQUENCE_COLUMNS = (
    "sequence_id", "split", "run", "scenario", "first_window_index", "last_window_index",
    "first_window_start_ns", "window_ids", "label", "label_id", "exclusion_reason",
)


@dataclass
class SequenceSet:
    stats: np.ndarray        # [K, 10, 34] kept sequences; statistics are the second-stage scaled values
    table: pd.DataFrame      # one row per kept sequence, with its 10 source window_ids
    excluded: pd.DataFrame   # one row per label-excluded sequence, with the reason
    report: dict             # counts, reconciliation checks, break reasons


# --------------------------------------------------------------------------- segmentation

def _sorted_graph_index(graph_index, stats):
    missing = [c for c in GRAPH_INDEX_NEEDED if c not in graph_index.columns]
    if missing:
        raise KeyError(f"graph_index missing columns {missing}")
    g = graph_index.reset_index(drop=True)
    stats = np.asarray(stats, dtype=float)
    if stats.shape != (len(g), N_STATS):
        raise ValueError(f"stats must be [{len(g)}, {N_STATS}], got {stats.shape}")
    if g.duplicated(["split", "run", "window_index"]).any():
        raise ValueError("duplicate (split, run, window_index) in graph_index")
    order = g.sort_values(["split", "run", "window_index"], kind="stable").index.to_numpy()
    return g.loc[order].reset_index(drop=True), stats[order]


def _scenario_values(g):
    """Scenario per row as strings, with missing values as ''. Empty when the table has no scenario."""
    if "scenario" not in g.columns:
        return np.array([""] * len(g), dtype=object)
    col = g["scenario"].astype(object)
    return np.where(col.isna().to_numpy(), "", col.astype(str).to_numpy()).astype(object)


def _pair_reasons(g):
    """For each adjacent pair in sorted order: None if the two windows link, else the break reason."""
    valid = g["valid"].to_numpy(dtype=bool)
    split = g["split"].to_numpy(dtype=object)
    run = g["run"].to_numpy(dtype=object)
    scenario = _scenario_values(g)
    index = g["window_index"].to_numpy(dtype=np.int64)
    start = g["window_start_ns"].to_numpy(dtype=np.int64)
    reasons = []
    for i in range(len(g) - 1):
        if not (valid[i] and valid[i + 1]):
            reasons.append("invalid_graph")
        elif split[i] != split[i + 1] or run[i] != run[i + 1]:
            reasons.append("split_or_run_change")
        elif scenario[i] != scenario[i + 1]:
            reasons.append("scenario_change")
        elif index[i + 1] - index[i] != 1 or start[i + 1] - start[i] > MAX_TIME_STEP_NS:
            reasons.append("time_gap")
        else:
            reasons.append(None)
    return reasons


def _segments(g, reasons):
    """Maximal runs of valid windows that link pairwise, as lists of row positions."""
    valid = g["valid"].to_numpy(dtype=bool)
    segments, current = [], []
    for i in range(len(g)):
        if not valid[i]:
            if current:
                segments.append(current)
            current = []
            continue
        # When `current` is non-empty its last element is i - 1, so reasons[i - 1] is the pair (i-1, i).
        if current and reasons[i - 1] is None:
            current.append(i)
        else:
            if current:
                segments.append(current)
            current = [i]
    if current:
        segments.append(current)
    return segments


def expected_sequence_count(graph_index, seq_len=SEQ_LEN):
    """Independent count: sum of max(L - (seq_len - 1), 0) over contiguous valid segments of length L.

    Vectorized with cumulative sums over link flags. It never enumerates sequences.
    Returns (count, sorted list of segment lengths).
    """
    g = graph_index.sort_values(["split", "run", "window_index"], kind="stable").reset_index(drop=True)
    valid = g["valid"].to_numpy(dtype=bool)
    n = valid.size
    if n == 0:
        return 0, []
    split = g["split"].to_numpy(dtype=object)
    run = g["run"].to_numpy(dtype=object)
    scenario = _scenario_values(g)
    index = g["window_index"].to_numpy(dtype=np.int64)
    start = g["window_start_ns"].to_numpy(dtype=np.int64)
    linked = np.zeros(n - 1, dtype=bool)
    if n > 1:
        same_unit = ((split[1:] == split[:-1]).astype(bool) & (run[1:] == run[:-1]).astype(bool)
                     & (scenario[1:] == scenario[:-1]).astype(bool))
        linked = (
            valid[1:] & valid[:-1] & same_unit
            & (np.diff(index) == 1) & (np.diff(start) <= MAX_TIME_STEP_NS)
        )
    new_segment = np.concatenate([[True], ~linked])
    segment_id = np.cumsum(new_segment) - 1
    counts = np.bincount(segment_id[valid], minlength=int(segment_id[-1]) + 1)
    lengths = counts[counts > 0]
    total = int(np.maximum(lengths - (seq_len - 1), 0).sum())
    return total, sorted(int(x) for x in lengths)


# --------------------------------------------------------------------------- sequences

def build_sequences(graph_index, stats, seq_len=SEQ_LEN):
    """Enumerate every stride-1 sequence inside valid segments, label it, and reconcile the counts.

    graph_index: graph_builder.graph_index_table output.
    stats: [G, 34] second-stage scaled statistics, row-aligned with graph_index (see fit_stat_scaler).
    Raises RuntimeError if the enumeration disagrees with the independent count.
    """
    if STRIDE != 1:
        raise RuntimeError("the brief fixes stride at 1")
    g, stats = _sorted_graph_index(graph_index, stats)
    reasons = _pair_reasons(g)
    segments = _segments(g, reasons)

    valid = g["valid"].to_numpy(dtype=bool)
    window_ids = g["window_id"].to_numpy(dtype=object)
    scenario = _scenario_values(g)
    labels = g["label"].to_numpy(dtype=object)
    split = g["split"].to_numpy(dtype=object)
    run = g["run"].to_numpy(dtype=object)
    window_index = g["window_index"].to_numpy(dtype=np.int64)
    start_ns = g["window_start_ns"].to_numpy(dtype=np.int64)

    kept_rows, excluded_rows, kept_stats = [], [], []
    enumerated = 0
    for segment in segments:
        for first in range(0, len(segment) - seq_len + 1):      # stride 1
            pos = segment[first:first + seq_len]
            if not valid[pos].all():
                raise RuntimeError("internal error: sequence contains an invalid window")
            enumerated += 1
            label, reason = resolve_label([labels[p] for p in pos])
            row = dict(
                sequence_id=f"seq|{window_ids[pos[0]]}",     # stable: derived from the first graph_id
                split=split[pos[0]],
                run=run[pos[0]],
                scenario=scenario[pos[0]] or None,
                first_window_index=int(window_index[pos[0]]),
                last_window_index=int(window_index[pos[-1]]),
                first_window_start_ns=int(start_ns[pos[0]]),
                window_ids=tuple(window_ids[p] for p in pos),
                label=label,
                label_id=None if label is None else label_id(label),
                exclusion_reason=reason,
            )
            if reason is None:
                kept_rows.append(row)
                kept_stats.append(stats[pos])
            else:
                excluded_rows.append(row)

    segment_lengths = sorted(len(s) for s in segments)
    expected, expected_lengths = expected_sequence_count(graph_index, seq_len)
    kept, excluded = len(kept_rows), len(excluded_rows)

    if enumerated != expected or segment_lengths != expected_lengths:
        raise RuntimeError(
            f"enumerated {enumerated} sequences but the independent count is {expected}; "
            "segment lengths differ. Do not use these outputs."
        )
    if kept + excluded != enumerated:
        raise RuntimeError("kept + excluded does not equal enumerated")
    difference = expected - kept
    if difference != excluded:
        raise RuntimeError("expected - kept is not explained by label exclusion")

    # Boundaries that cut segments: a pair where at least one side is valid.
    boundary = Counter()
    for i, reason in enumerate(reasons):
        if reason is not None and (valid[i] or valid[i + 1]):
            boundary[reason] += 1

    report = {
        "graph_windows": int(len(g)),
        "valid_windows": int(valid.sum()),
        "invalid_windows": int((~valid).sum()),
        "segments": len(segments),
        "segment_lengths": segment_lengths,
        "boundary_reasons": dict(boundary),
        "expected_independent": expected,
        "enumerated": enumerated,
        "kept": kept,
        "excluded_multiple_attack_types": excluded,
        "difference_expected_minus_kept": difference,
        "kept_label_counts": dict(Counter(r["label"] for r in kept_rows)),
        "checks": {
            "enumerated_equals_independent_count": True,
            "segment_lengths_match": True,
            "kept_plus_excluded_equals_enumerated": True,
            "difference_equals_label_exclusions": True,
        },
    }
    table = pd.DataFrame(kept_rows, columns=list(SEQUENCE_COLUMNS))
    excluded_table = pd.DataFrame(excluded_rows, columns=list(SEQUENCE_COLUMNS))
    stats_out = np.stack(kept_stats) if kept_stats else np.zeros((0, seq_len, N_STATS))
    return SequenceSet(stats=stats_out, table=table, excluded=excluded_table, report=report)


def assemble_inputs(seq_stats, gat_embeddings):
    """[K, 10, 34] statistics + [K, 10, 64] GAT block -> [K, 10, 98], ordered [GAT | stats].

    The GAT block is Neural Models's and is not produced in Week 1.
    """
    seq_stats = np.asarray(seq_stats, dtype=float)
    gat = np.asarray(gat_embeddings, dtype=float)
    if seq_stats.ndim != 3 or seq_stats.shape[1:] != (SEQ_LEN, N_STATS):
        raise ValueError(f"seq_stats must be [K, {SEQ_LEN}, {N_STATS}], got {seq_stats.shape}")
    if gat.shape != (seq_stats.shape[0], SEQ_LEN, 64):
        raise ValueError(f"gat_embeddings must be [K, {SEQ_LEN}, 64], got {gat.shape}")
    return np.concatenate([gat, seq_stats], axis=2)
