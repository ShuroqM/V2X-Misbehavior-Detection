"""Stage 2 helpers: standardize the GAT embeddings on Train only and assemble ordered 10 x 98 inputs.

98-D window vector = [64 standardized GAT embedding | 34 statistics as scaled by Graph Construction].
The authors z-score each of the 98 columns on Train graphs. A column-wise z-score is the same as
scaling the 64 and the 34 separately, so Graph Construction's scaled statistics are used as delivered and only the
64 GAT columns are scaled here. No further 98-D scaler is applied.
"""
import json
import numpy as np
import pandas as pd


def fit_embedding_scaler(emb, split, valid=None):
    """mean and std (ddof 1, as MATLAB std(...,0,...) over Train graphs; std below 1e-6 or non-finite -> 1."""
    m = (np.asarray(split) == "Train")
    if valid is not None:
        m &= np.asarray(valid, bool)
    assert m.sum() > 1, "no Train graphs"
    mean = emb[m].astype(np.float64).mean(0)
    std = emb[m].astype(np.float64).std(0, ddof=1)
    std = np.where(~np.isfinite(std) | (std < 1e-6), 1.0, std)
    return dict(mean=mean.tolist(), std=std.tolist(), fitted_on="Train", n_graphs=int(m.sum()), ddof=1)


def apply_embedding_scaler(emb, sc):
    return ((emb.astype(np.float64) - np.array(sc["mean"])) / np.array(sc["std"])).astype(np.float32)


def load_role3(handoff_dir):
    d = str(handoff_dir)
    seq = pd.read_csv(f"{d}/sequence_index.csv.gz")
    st = np.load(f"{d}/sequence_stats_34.npz", allow_pickle=True)
    sc = json.load(open(f"{d}/stat_scaler.json"))
    gi = pd.read_csv(f"{d}/graph_index.csv")
    return seq, st, sc, gi


def check_alignment(graph_ids_emb, gi, seq, st):
    """Strict ID checks. Raises on any missing, duplicate, extra, reordered or mismatched id."""
    ge = np.asarray(graph_ids_emb).astype(str)
    if len(set(ge)) != len(ge):
        raise ValueError("duplicate graph ids in the embedding file")
    ref = gi["graph_id"].to_numpy().astype(str)
    if len(ref) != len(ge) or not (ref == ge).all():
        missing = set(ref) - set(ge); extra = set(ge) - set(ref)
        raise ValueError(f"graph ids differ from Graph Construction graph_index: missing {len(missing)}, extra {len(extra)}, "
                         f"or reordered (same sets: {not missing and not extra})")
    sid = seq["sequence_id"].to_numpy().astype(str)
    if len(set(sid)) != len(sid):
        raise ValueError("duplicate sequence ids in Graph Construction's index")
    sids = np.asarray(st["sequence_id"]).astype(str)
    if len(sids) != len(sid) or not (sids == sid).all():
        raise ValueError("sequence_stats_34 order or ids differ from sequence_index")
    known = set(ref)
    for w in seq["window_ids"]:
        ids = w.split(";")
        if len(ids) != 10 or any(i not in known for i in ids):
            raise ValueError(f"sequence references unknown graph ids or has != 10 windows: {w[:80]}")


def fit_extra_scaler(extra, split, valid=None):
    """Extra per-window columns (Graph Construction consistency features): signed log1p, then z-score on Train graphs (ddof 1, std<1e-6 -> 1)."""
    t = np.sign(extra) * np.log1p(np.abs(extra))
    m = (np.asarray(split) == "Train")
    if valid is not None:
        m &= np.asarray(valid, bool)
    mean = t[m].astype(np.float64).mean(0); std = t[m].astype(np.float64).std(0, ddof=1)
    std = np.where(~np.isfinite(std) | (std < 1e-6), 1.0, std)
    return dict(mean=mean.tolist(), std=std.tolist(), transform="sign*log1p(abs)", fitted_on="Train", n_graphs=int(m.sum()), ddof=1)


def apply_extra_scaler(extra, sc):
    t = np.sign(extra) * np.log1p(np.abs(extra))
    return ((t.astype(np.float64) - np.array(sc["mean"])) / np.array(sc["std"])).astype(np.float32)


def load_consistency_windows(path, graph_ids):
    """Graph Construction window_consistency_29.csv.gz aligned to the graph order. Strict: every graph id must be present."""
    df = pd.read_csv(path, index_col=0)
    ids = np.asarray(graph_ids).astype(str)
    missing = set(ids) - set(df.index.astype(str))
    if missing:
        raise ValueError(f"{len(missing)} graph ids missing from the consistency file")
    out = df.loc[ids]
    if not np.isfinite(out.to_numpy()).all():
        raise ValueError("non-finite consistency features")
    return out.to_numpy(np.float64), list(out.columns)


def assemble(emb_std, graph_ids, seq, st, extra_std=None):
    """Returns X [K,10,98(+k)] float32, y [K], sequence_ids [K], split [K]. Order = Graph Construction's sequence index.
    extra_std: optional [N,k] standardized per-window columns appended after the 98 (default: none -> exactly 98)."""
    row = {g: i for i, g in enumerate(np.asarray(graph_ids).astype(str))}
    idx = np.array([[row[i] for i in w.split(";")] for w in seq["window_ids"]], dtype=np.int64)   # [K,10]
    stats = np.asarray(st["stats"], dtype=np.float32)                                              # [K,10,34]
    parts = [emb_std[idx], stats] + ([extra_std[idx]] if extra_std is not None else [])
    X = np.concatenate(parts, axis=2).astype(np.float32)
    assert X.shape == (len(seq), 10, 98 + (0 if extra_std is None else extra_std.shape[1])) and np.isfinite(X).all()
    return X, seq["label_id"].to_numpy().astype(np.int64), seq["sequence_id"].to_numpy().astype(str), seq["split"].to_numpy().astype(str)


def verify_stats_against_raw(graph_ids, stats_raw, sc, seq, st, atol=1e-5):
    """Recompute Graph Construction's scaled statistics from raw graph statistics and its scaler; must equal what it delivered."""
    row = {g: i for i, g in enumerate(np.asarray(graph_ids).astype(str))}
    idx = np.array([[row[i] for i in w.split(";")] for w in seq["window_ids"]], dtype=np.int64)
    re = (stats_raw[idx] - np.array(sc["mean"])) / np.array(sc["scale"])
    diff = float(np.abs(re - st["stats"]).max())
    if diff > atol:
        raise ValueError(f"scaled statistics differ from raw + stat_scaler by {diff}")
    return diff
