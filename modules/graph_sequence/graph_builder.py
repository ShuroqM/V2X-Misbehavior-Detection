"""Graph Construction graph_builder: one-second windows -> global directed communication graphs.

Rules per window (Classification handoff v2 build rules, Graph Construction brief steps 2-6):
  1. Drop self-messages (sender key == receiver key). They are counted, then ignored for the
     graph, the statistics and the label.
  2. Standardized inputs. The production path reads Data Preparation's approved standardized columns
     (approved_input.ApprovedStandardization). The legacy MessageScaler (fitted on Train raw rows) is kept
     only for the synthetic examples and unit tests.
  3. Map endpoints to node keys (NodeKeyContract). Keys are bookkeeping only: they are stored in
     node_map and never enter X.
  4. Binary directed adjacency: A[receiver, sender] = 1, repeated messages give one edge, and a
     self-loop on every node. edge_index is [sender; receiver] (PyG source/target), self-loops included.
  5. X is [N, 8]. Every node starts at the window mean of the retained standardized rows. Each
     sender is then overwritten by its last retained row in time order (ORDER_COLUMN, then
     receiver_file, then source_row). Receiver-only nodes keep the window mean.
  6. The 34 statistics use the retained standardized rows (graph_statistics.py).
  7. A window is invalid when nothing is retained (reason no_non_self_messages) or when it holds
     two attack classes (reason multiple_attack_types). The label comes from labels.resolve_label.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from contracts import (
    CLASS_IDS,
    N_PHYS,
    PHYSICAL_VARIABLES,
    NORMAL,
    ORDER_COLUMN,
    P0_NODE_KEYS,
    SUBSET_ATTACK_TYPE,
    TRAIN,
)
from contracts import WINDOW_NS
from graph_statistics import STAT_NAMES, compute_graph_statistics
from labels import label_id, resolve_label

# Data Preparation normalized columns used for the eight physical variables (Classification physical_matrix order).
ROLE2_FEATURE_COLUMNS = (
    "sender_pos_x", "sender_pos_y", "sender_spd", "sender_acl", "sender_hed",
    "receiver_pos_x", "receiver_pos_y",
)
REQUIRED_MESSAGE_COLUMNS = (
    "split", "run", "window_id", "receiver_file", "source_row", ORDER_COLUMN,
) + ROLE2_FEATURE_COLUMNS
REQUIRED_WINDOW_COLUMNS = ("window_id", "split", "run", "window_index", "window_start_ns", "message_count")

EPS = float(np.finfo(float).eps)


# --------------------------------------------------------------------------- keys and features

def normalize_key(value):
    """Endpoint identifier -> canonical string. Integral floats lose the '.0'. Missing values raise."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        raise ValueError("missing endpoint identifier")
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        value = int(value)
    text = str(value).strip()
    if not text:
        raise ValueError("empty endpoint identifier")
    return text


def endpoint_keys(df, contract=P0_NODE_KEYS):
    """Sender and receiver node keys as object arrays, under the given contract."""
    _require_columns(df, (contract.sender_column, contract.receiver_column), "endpoint keys")
    senders = np.array([normalize_key(v) for v in df[contract.sender_column].to_numpy()], dtype=object)
    receivers = np.array([normalize_key(v) for v in df[contract.receiver_column].to_numpy()], dtype=object)
    return senders, receivers


def raw_physical_matrix(df):
    """Data Preparation rows -> [rows, 8] raw physical variables, in PHYSICAL_VARIABLES order.

    Same formulas as Classification physical_matrix (tested against it), but a non-finite input gives NaN
    instead of raising, so the builder can apply the documented imputation rule.
    """
    _require_columns(df, ROLE2_FEATURE_COLUMNS, "physical variables")
    x, y, spd, acl, hed, rx, ry = (df[c].to_numpy(dtype=float, na_value=np.nan) for c in ROLE2_FEATURE_COLUMNS)
    with np.errstate(invalid="ignore"):
        sin = np.sin(np.radians(hed))
        cos = np.cos(np.radians(hed))
        out = np.column_stack([
            x, y,
            spd * sin, spd * cos,
            acl * sin, acl * cos,
            hed,
            np.hypot(x - rx, y - ry),
        ])
    assert out.shape[1] == N_PHYS
    return out


def message_attack_types(df, subset_attack_type=SUBSET_ATTACK_TYPE):
    """Attack class per message row: 'normal' or a class name from CLASS_IDS.

    If the table has an `attack_type` column it is used, and it must agree with `attacker` when
    both exist. Otherwise attacker == 1 maps to subset_attack_type (the Week 1 subset has one class).
    """
    if subset_attack_type not in CLASS_IDS or subset_attack_type == NORMAL:
        raise ValueError(f"subset_attack_type must be an attack class, got {subset_attack_type!r}")
    if "attack_type" in df.columns:
        types = df["attack_type"].astype(str).to_numpy(dtype=object)
        unknown = sorted(set(types) - set(CLASS_IDS))
        if unknown:
            raise ValueError(f"unknown attack_type values: {unknown}")
        if "attacker" in df.columns:
            flag = df["attacker"].to_numpy().astype(int) == 1
            if not np.array_equal(flag, types != NORMAL):
                raise ValueError("attacker and attack_type disagree on some rows")
        return types
    _require_columns(df, ("attacker",), "attack labels")
    attacker = df["attacker"].to_numpy()
    if not np.isin(attacker, [0, 1]).all():
        raise ValueError("attacker must be 0 or 1")
    return np.where(attacker.astype(int) == 1, subset_attack_type, NORMAL).astype(object)


class MessageScaler:
    """Train-fitted standardization of the eight physical variables.

    Fit: per column, mean and sample std (ddof 1) over the finite Train values; divisor 1 when the
    std is below eps. Transform: a non-finite input is replaced by the Train mean, so it becomes 0
    after standardization, and it is reported in the returned mask.
    """

    def __init__(self):
        self.mean_ = None
        self.scale_ = None

    @classmethod
    def from_arrays(cls, mean, scale):
        """Build a fitted scaler from known statistics (used by tests and for stored scalers)."""
        scaler = cls()
        mean = np.asarray(mean, dtype=float)
        scale = np.asarray(scale, dtype=float)
        if mean.shape != (N_PHYS,) or scale.shape != (N_PHYS,) or (scale <= 0).any():
            raise ValueError("mean and scale must be positive-scale vectors of length 8")
        scaler.mean_, scaler.scale_ = mean, scale
        return scaler

    @property
    def fitted(self):
        return self.mean_ is not None

    def fit(self, raw):
        raw = np.asarray(raw, dtype=float)
        if raw.ndim != 2 or raw.shape[1] != N_PHYS:
            raise ValueError(f"expected [rows, {N_PHYS}] raw values, got {raw.shape}")
        mean = np.empty(N_PHYS)
        scale = np.empty(N_PHYS)
        for j in range(N_PHYS):
            values = raw[:, j][np.isfinite(raw[:, j])]
            if values.size < 2:
                raise ValueError(f"need at least two finite Train values for column {j}")
            mean[j] = values.mean()
            sd = values.std(ddof=1)
            scale[j] = 1.0 if sd < EPS else sd
        self.mean_, self.scale_ = mean, scale
        return self

    def standardized_rows(self, messages):
        """Common interface with approved_input.ApprovedStandardization: (Z, bad) for a message table."""
        return self.transform(raw_physical_matrix(messages))

    def transform(self, raw):
        """Return (Z, bad) where bad is a boolean mask of imputed (non-finite) cells."""
        if not self.fitted:
            raise RuntimeError("call fit before transform")
        raw = np.asarray(raw, dtype=float)
        if raw.ndim != 2 or raw.shape[1] != N_PHYS:
            raise ValueError(f"expected [rows, {N_PHYS}] raw values, got {raw.shape}")
        bad = ~np.isfinite(raw)
        filled = np.where(bad, self.mean_, raw)
        return (filled - self.mean_) / self.scale_, bad


def fit_message_scaler(messages, contract=P0_NODE_KEYS):
    """Fit the MessageScaler on Train retained messages (self-messages removed). Other splits are ignored."""
    train = messages[messages["split"] == TRAIN]
    if train.empty:
        raise ValueError("no Train messages to fit the message scaler")
    senders, receivers = endpoint_keys(train, contract)
    retained = senders != receivers
    return MessageScaler().fit(raw_physical_matrix(train)[retained])


# --------------------------------------------------------------------------- graphs

@dataclass
class GraphSnapshot:
    """One window as a global directed communication graph, with its bookkeeping."""

    window_id: str
    split: str
    run: str
    window_index: int
    window_start_ns: int
    valid: bool
    exclusion_reason: str | None
    label: str | None
    label_id: int | None
    attack_types: tuple
    node_map: dict                      # node key -> row index. Bookkeeping, not features.
    X: np.ndarray | None                # [N, 8] standardized node features
    A: np.ndarray | None                # [N, N]; A[receiver, sender] = 1; diagonal = 1
    edge_index: np.ndarray | None       # [2, E + N]; row 0 = sender, row 1 = receiver; self-loops included
    stats: np.ndarray | None            # [34] raw (message-standardized) statistics; None when invalid
    n_nodes: int
    n_messages_raw: int                 # every row of the window, self-messages included
    n_messages: int                     # M: retained rows used for statistics and labels
    n_self_messages_dropped: int
    n_non_self_edges: int               # E: distinct directed non-self edges (density numerator)
    n_imputed_values: int               # non-finite physical cells replaced by the Train mean
    role2_valid: object = None          # Data Preparation's structural flag, kept for comparison only
    role2_label: object = None
    notes: dict = field(default_factory=dict)
    scenario: object = None             # Data Preparation scenario name: Normal, CPO, CSO or Replay
    convention: object = None           # window convention: audit or floored


def build_graphs(messages, windows, scaler, contract=P0_NODE_KEYS, subset_attack_type=SUBSET_ATTACK_TYPE):
    """Build one GraphSnapshot per row of `windows`, ordered by (split, run, window_index).

    messages: Data Preparation windowed observations (must include window_id).
    windows: Data Preparation window metadata. Its message_count must match the messages per window_id.
    scaler: a fitted MessageScaler (fit on Train only).
    """
    uses_raw = isinstance(scaler, MessageScaler)       # legacy path standardizes raw Data Preparation columns itself
    base = tuple(c for c in REQUIRED_MESSAGE_COLUMNS if c not in ROLE2_FEATURE_COLUMNS)
    source = ROLE2_FEATURE_COLUMNS if uses_raw else tuple(PHYSICAL_VARIABLES)
    _require_columns(messages, base + source + (contract.sender_column, contract.receiver_column), "messages")
    _require_columns(windows, REQUIRED_WINDOW_COLUMNS, "windows")
    if hasattr(scaler, "fitted") and not scaler.fitted:
        raise RuntimeError("scaler is not fitted")
    if windows["window_id"].duplicated().any():
        raise ValueError("duplicate window_id values in the window table")

    window_rows = windows.to_dict("records")
    known = {row["window_id"] for row in window_rows}
    unknown = set(messages["window_id"]) - known
    if unknown:
        raise ValueError(f"{len(unknown)} message window_id values are missing from the window table, e.g. {sorted(unknown)[:3]}")
    counts = messages["window_id"].value_counts()
    for row in window_rows:
        n_table = int(row["message_count"])
        n_found = int(counts.get(row["window_id"], 0))
        if n_table != n_found:
            raise ValueError(
                f"window {row['window_id']}: message_count {n_table} in the window table, {n_found} messages found"
            )

    senders, receivers = endpoint_keys(messages, contract)
    attack = message_attack_types(messages, subset_attack_type)
    Z_all, bad = scaler.standardized_rows(messages)
    bad_per_row = bad.sum(axis=1)
    scenario_of = (messages.groupby("window_id", sort=False)["scenario"].first().to_dict()
                   if "scenario" in messages.columns else {})
    convention_of = ({row["window_id"]: row.get("mode") for row in window_rows}
                     if "mode" in windows.columns else {})

    work = pd.DataFrame({
        "window_id": messages["window_id"].to_numpy(dtype=object),
        "t": messages[ORDER_COLUMN].to_numpy(dtype=np.int64),
        "rf": messages["receiver_file"].astype(str).to_numpy(dtype=object),
        "sr": messages["source_row"].to_numpy(dtype=np.int64),
        "pos": np.arange(len(messages)),
        "sk": senders,
        "rk": receivers,
        "at": attack,
    })
    work = work.sort_values(["window_id", "t", "rf", "sr"], kind="stable")
    grouped = {wid: g for wid, g in work.groupby("window_id", sort=False)}

    graphs = []
    for row in window_rows:
        g = grouped.get(row["window_id"])
        row = dict(row)
        row["_scenario"] = scenario_of.get(row["window_id"])
        row["_convention"] = convention_of.get(row["window_id"])
        graphs.append(_build_one(row, g, Z_all, bad_per_row))
    graphs.sort(key=lambda gr: (gr.split, gr.run, gr.window_index))
    return graphs


def _build_one(meta, g, Z_all, bad_per_row):
    n_raw = 0 if g is None else len(g)
    if g is None:
        pos = np.empty(0, dtype=np.int64)
        sk = np.empty(0, dtype=object)
        rk = np.empty(0, dtype=object)
        at = np.empty(0, dtype=object)
    else:
        pos = g["pos"].to_numpy(dtype=np.int64)
        sk = g["sk"].to_numpy(dtype=object)
        rk = g["rk"].to_numpy(dtype=object)
        at = g["at"].to_numpy(dtype=object)

    retained = sk != rk
    n_self = int((~retained).sum())
    pos, sk, rk, at = pos[retained], sk[retained], rk[retained], at[retained]
    m = int(pos.size)

    header = dict(
        window_id=meta["window_id"],
        scenario=meta.get("_scenario"),
        convention=meta.get("_convention"),
        split=str(meta["split"]),
        run=str(meta["run"]),
        window_index=int(meta["window_index"]),
        window_start_ns=int(meta["window_start_ns"]),
        n_messages_raw=n_raw,
        n_self_messages_dropped=n_self,
        n_messages=m,
        n_imputed_values=int(bad_per_row[pos].sum()) if m else 0,
        role2_valid=bool(meta["valid"]) if "valid" in meta and meta["valid"] is not None else None,
        role2_label=meta.get("label"),
    )

    if m == 0:
        return _invalid(header, "no_non_self_messages", nodes=0, edges=0, attack_types=())

    # Nodes (keys are bookkeeping only).
    nodes = sorted(set(sk) | set(rk))
    node_map = {key: i for i, key in enumerate(nodes)}
    n = len(nodes)

    # Binary directed adjacency with self-loops; edge_index = [sender; receiver].
    pairs = sorted(set(zip(sk.tolist(), rk.tolist())))
    e = len(pairs)
    A = np.zeros((n, n))
    for s, r in pairs:
        A[node_map[r], node_map[s]] = 1.0
    np.fill_diagonal(A, 1.0)
    src = [node_map[s] for s, _ in pairs] + list(range(n))
    dst = [node_map[r] for _, r in pairs] + list(range(n))
    edge_index = np.array([src, dst], dtype=np.int64)

    # Node features: window mean, then each sender's last retained row in time order.
    Z = Z_all[pos]
    X = np.tile(Z.mean(axis=0), (n, 1))
    last_row = {}
    for i, s in enumerate(sk.tolist()):
        last_row[s] = i
    for s, i in last_row.items():
        X[node_map[s]] = Z[i]

    # Validity and label.
    attack_types = tuple(sorted({x for x in at.tolist() if x != NORMAL}))
    if n < 2 or e < 1:
        return _invalid(header, "fewer_than_two_nodes_or_no_edge", nodes=n, edges=e, attack_types=attack_types,
                        node_map=node_map, X=X, A=A, edge_index=edge_index)
    label, reason = resolve_label(at.tolist())
    if reason is not None:
        return _invalid(header, reason, nodes=n, edges=e, attack_types=attack_types,
                        node_map=node_map, X=X, A=A, edge_index=edge_index)

    stats = compute_graph_statistics(Z, n_nodes=n, n_non_self_edges=e)
    return GraphSnapshot(
        **header,
        valid=True,
        exclusion_reason=None,
        label=label,
        label_id=label_id(label),
        attack_types=attack_types,
        node_map=node_map,
        X=X,
        A=A,
        edge_index=edge_index,
        stats=stats,
        n_nodes=n,
        n_non_self_edges=e,
    )


def _invalid(header, reason, nodes, edges, attack_types, node_map=None, X=None, A=None, edge_index=None):
    return GraphSnapshot(
        **header,
        valid=False,
        exclusion_reason=reason,
        label=None,
        label_id=None,
        attack_types=attack_types,
        node_map=node_map or {},
        X=X,
        A=A,
        edge_index=edge_index,
        stats=None,
        n_nodes=nodes,
        n_non_self_edges=edges,
    )


# --------------------------------------------------------------------------- tables for other roles

GRAPH_INDEX_COLUMNS = (
    "graph_id", "window_id", "convention", "split", "run", "scenario", "window_index",
    "window_start_ns", "window_end_ns", "valid", "exclusion_reason",
    "label", "label_id", "attack_types", "n_nodes", "n_messages_raw", "n_messages",
    "n_self_messages_dropped", "n_non_self_edges", "n_imputed_values", "role2_valid", "role2_label",
)


def graph_index_table(graphs):
    """One row per window. Statistics are kept separately, in graph_stats_matrix."""
    rows = []
    for g in graphs:
        rows.append(dict(
            graph_id=g.window_id,
            window_id=g.window_id,
            convention=g.convention,
            split=g.split,
            run=g.run,
            scenario=g.scenario,
            window_index=g.window_index,
            window_start_ns=g.window_start_ns,
            window_end_ns=g.window_start_ns + WINDOW_NS,
            valid=g.valid,
            exclusion_reason=g.exclusion_reason,
            label=g.label,
            label_id=g.label_id,
            attack_types=",".join(g.attack_types),
            n_nodes=g.n_nodes,
            n_messages_raw=g.n_messages_raw,
            n_messages=g.n_messages,
            n_self_messages_dropped=g.n_self_messages_dropped,
            n_non_self_edges=g.n_non_self_edges,
            n_imputed_values=g.n_imputed_values,
            role2_valid=g.role2_valid,
            role2_label=g.role2_label,
        ))
    table = pd.DataFrame(rows, columns=list(GRAPH_INDEX_COLUMNS))
    table["valid"] = table["valid"].astype(bool)
    table["window_index"] = table["window_index"].astype("int64")
    table["window_start_ns"] = table["window_start_ns"].astype("int64")
    return table


def graph_stats_matrix(graphs):
    """[G, 34] raw statistics aligned with graph_index_table rows. Invalid graphs are all NaN."""
    out = np.full((len(graphs), len(STAT_NAMES)), np.nan)
    for i, g in enumerate(graphs):
        if g.valid:
            out[i] = g.stats
    return out


def message_trace(messages, contract=P0_NODE_KEYS, subset_attack_type=SUBSET_ATTACK_TYPE):
    """One row per observation: where it went (window_id), its keys, self flag and class.

    Use it to trace any graph or sequence back to source rows (receiver_file, source_row).
    """
    senders, receivers = endpoint_keys(messages, contract)
    table = pd.DataFrame({
        "window_id": messages["window_id"].to_numpy(dtype=object),
        "split": messages["split"].to_numpy(dtype=object),
        "run": messages["run"].to_numpy(dtype=object),
        "receiver_file": messages["receiver_file"].to_numpy(dtype=object),
        "source_row": messages["source_row"].to_numpy(dtype=np.int64),
        "sender_key": senders,
        "receiver_key": receivers,
        "self_message": senders == receivers,
        "attack_type": message_attack_types(messages, subset_attack_type),
    })
    for optional in ("messageID", "sendTime", ORDER_COLUMN):
        if optional in messages.columns:
            table[optional] = messages[optional].to_numpy()
    return table


def role2_agreement(graph_index):
    """Compare Graph Construction's validity and label with Data Preparation's flags. Differences are reported, not hidden.

    Data Preparation counts self-messages in its node set and labels a window Data Replay when any row has
    attacker == 1. Graph Construction drops self-messages first and labels only retained messages, so the two
    can differ on windows with a self-message that carries an attack.
    """
    has = graph_index["role2_valid"].notna()
    ours_valid = graph_index.loc[has, "valid"].astype(bool)
    theirs_valid = graph_index.loc[has, "role2_valid"].astype(bool)
    role2_names = {"Data Replay": "data_replay", "Normal": "normal"}
    theirs_label = graph_index.loc[has, "role2_label"].map(lambda x: role2_names.get(x, x))
    both_valid = ours_valid & theirs_valid
    label_mismatch = (graph_index.loc[has, "label"] != theirs_label) & both_valid
    return {
        "windows_compared": int(has.sum()),
        "valid_flag_mismatches": int((ours_valid != theirs_valid).sum()),
        "label_mismatches_on_windows_valid_in_both": int(label_mismatch.sum()),
    }


def key_overlap_report(messages, contract=P0_NODE_KEYS):
    """Diagnostics for the approved node-key contract. Run it on the real subset before the full run.

    receiver_keys_seen_as_sender: share of receiver keys that also appear as sender keys.
      Near 1 suggests one identity space is plausible. Near 0 means the two columns cannot be merged.
    """
    senders, receivers = endpoint_keys(messages, contract)
    recv_set = set(receivers.tolist())
    send_set = set(senders.tolist())
    overlap = len(recv_set & send_set) / max(len(recv_set), 1)
    self_count = int((senders == receivers).sum())
    return {
        "contract": contract.name,
        "confirmed": False,  # diagnostic evidence is distinct from team approval
        "team_approved": contract.confirmed,
        "distinct_sender_keys": len(send_set),
        "distinct_receiver_keys": len(recv_set),
        "receiver_keys_seen_as_sender": round(overlap, 6),
        "self_messages": self_count,
        "self_message_share": self_count / max(len(senders), 1),
    }


def _require_columns(df, columns, what):
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"{what}: missing columns {missing}")
