import numpy as np
import pandas as pd
import pytest

from contracts import P0_NODE_KEYS, PHYSICAL_VARIABLES
from feature_names import PHYSICAL_VARIABLES as ROLE4_VARIABLES
from graph_builder import (
    GRAPH_INDEX_COLUMNS,
    MessageScaler,
    build_graphs,
    fit_message_scaler,
    graph_index_table,
    graph_stats_matrix,
    key_overlap_report,
    message_attack_types,
    role2_agreement,
    message_trace,
    normalize_key,
    raw_physical_matrix,
)
from graph_statistics import STAT_NAMES
from physical_features import physical_matrix as role4_physical_matrix
from synthetic import row, simulate_dataset, windowed

IDENTITY = MessageScaler.from_arrays(np.zeros(8), np.ones(8))


def build(rows, scaler=IDENTITY, **kwargs):
    obs, win = windowed(rows, **kwargs)
    return build_graphs(obs, win, scaler), obs, win


def find(graphs, run, index=0):
    matches = [g for g in graphs if g.run == run and g.window_index == index]
    assert len(matches) == 1, f"expected one window for {run}/{index}"
    return matches[0]


# ----------------------------------------------------------------- nodes, edges, adjacency

def four_message_window(run="run_e"):
    # Edges: 2->1, 1->3, 3->2. The second 2->1 is a repeated message.
    return [
        row(run=run, receiver=1, sender=2, t_rcv=0),
        row(run=run, receiver=3, sender=1, t_rcv=100_000_000),
        row(run=run, receiver=2, sender=3, t_rcv=200_000_000),
        row(run=run, receiver=1, sender=2, t_rcv=300_000_000),
    ]


def test_nodes_edges_and_messages_are_counted_separately():
    graphs, _, _ = build(four_message_window())
    g = graphs[0]
    assert g.valid and g.exclusion_reason is None
    assert g.n_nodes == 3
    assert set(g.node_map) == {"1", "2", "3"}
    assert g.n_messages == 4 and g.n_messages_raw == 4     # messages
    assert g.n_non_self_edges == 3                          # edges: the repeat is not a new edge
    for sender, receiver in [("2", "1"), ("1", "3"), ("3", "2")]:
        assert g.A[g.node_map[receiver], g.node_map[sender]] == 1
    assert int((g.A - np.diag(np.diag(g.A))).sum()) == 3   # no other off-diagonal entries


def test_adjacency_selfloops_and_edge_index_agree():
    graphs, _, _ = build(four_message_window())
    g = graphs[0]
    n = g.n_nodes
    assert g.A.shape == (n, n)
    assert g.X.shape == (n, 8)
    assert g.edge_index.shape == (2, g.n_non_self_edges + n)     # non-self edges + one loop per node
    assert np.all(np.diag(g.A) == 1)
    src, dst = g.edge_index
    assert np.all(g.A[dst, src] == 1)                             # every edge_index column is an A entry
    assert int(g.A.sum()) == g.edge_index.shape[1]                # and vice versa
    loops = {(int(s), int(d)) for s, d in zip(src, dst) if s == d}
    assert loops == {(i, i) for i in range(n)}
    # Orientation: row 0 of edge_index is the sender, row 1 the receiver.
    s_idx, r_idx = g.node_map["2"], g.node_map["1"]
    assert (s_idx, r_idx) in set(zip(src.tolist(), dst.tolist()))
    assert g.A[r_idx, s_idx] == 1 and g.A[s_idx, r_idx] == 0


def test_density_excludes_self_loops():
    graphs, _, _ = build(four_message_window())
    g = graphs[0]
    assert g.stats[33] == pytest.approx(3 / (3 * 2))       # self-loops would give 6/6
    assert g.stats[32] == pytest.approx(np.log(1 + 4))    # ln(1 + M), M = 4 messages


def test_repeated_messages_make_one_edge_but_many_messages():
    rows = [row(run="r_rep", receiver=2, sender=1, t_rcv=i * 10_000_000, pos=(float(i), 0.0)) for i in range(5)]
    g = build(rows)[0][0]
    assert g.n_non_self_edges == 1
    assert g.n_messages == 5
    assert g.stats[33] == pytest.approx(0.5)              # 1 / (2 * 1)


# ----------------------------------------------------------------- node features

def test_receiver_only_node_starts_from_window_mean():
    rows = [
        row(run="r_init", receiver=2, sender=1, t_rcv=0, pos=(10.0, 0.0)),   # distance 10
        row(run="r_init", receiver=2, sender=3, t_rcv=1, pos=(30.0, 0.0)),   # distance 30
    ]
    g = build(rows)[0][0]
    np.testing.assert_allclose(g.X[g.node_map["2"]], [20, 0, 0, 0, 0, 0, 0, 20])   # receiver-only: mean
    np.testing.assert_allclose(g.X[g.node_map["1"]], [10, 0, 0, 0, 0, 0, 0, 10])   # sender: its row
    np.testing.assert_allclose(g.X[g.node_map["3"]], [30, 0, 0, 0, 0, 0, 0, 30])


def test_sender_takes_its_latest_row_by_time_not_by_input_order():
    rows = [
        row(run="r_last", receiver=2, sender=1, t_rcv=0, pos=(10.0, 0.0)),
        row(run="r_last", receiver=3, sender=1, t_rcv=500_000_000, pos=(50.0, 0.0)),
        row(run="r_last", receiver=2, sender=4, t_rcv=200_000_000, pos=(7.0, 0.0)),
    ]
    obs, win = windowed(rows, shuffle_seed=3)
    assert list(obs["rcvTime"]) != sorted(obs["rcvTime"]), "test needs scrambled input order"
    g = build_graphs(obs, win, IDENTITY)[0]
    assert g.X[g.node_map["1"]][0] == 50.0                  # latest by rcvTime, not the first row
    assert g.X[g.node_map["4"]][0] == 7.0
    assert g.X[g.node_map["2"]][0] == pytest.approx((10 + 50 + 7) / 3)   # receiver-only: mean of 3 rows


def test_node_features_use_standardized_values():
    scaler = MessageScaler.from_arrays(mean=[5, 0, 0, 0, 0, 0, 0, 0], scale=[2, 1, 1, 1, 1, 1, 1, 1])
    rows = [row(run="r_std", receiver=2, sender=1, t_rcv=0, pos=(9.0, 0.0))]
    g = build(rows, scaler=scaler)[0][0]
    assert g.X[g.node_map["1"]][0] == pytest.approx((9 - 5) / 2)   # 2.0


# ----------------------------------------------------------------- self-messages, labels, validity

def test_self_messages_are_dropped_and_do_not_label_the_window():
    rows = [
        row(run="r_self", receiver=1, sender=1, t_rcv=0, attacker=1),   # self-message carrying an attack
        row(run="r_self", receiver=2, sender=1, t_rcv=100_000_000),     # benign retained message
    ]
    g = build(rows)[0][0]
    assert g.n_messages_raw == 2 and g.n_self_messages_dropped == 1 and g.n_messages == 1
    assert g.label == "normal" and g.label_id == 0 and g.attack_types == ()
    assert g.n_nodes == 2 and g.n_non_self_edges == 1


def test_window_with_only_self_messages_is_excluded():
    g = build([row(run="r_only_self", receiver=1, sender=1, t_rcv=0)])[0][0]
    assert not g.valid
    assert g.exclusion_reason == "no_non_self_messages"
    assert g.X is None and g.A is None and g.edge_index is None
    assert g.stats is None and g.label is None
    assert g.n_self_messages_dropped == 1 and g.n_messages == 0


def test_window_labels_normal_single_attack_and_mixed_exclusion():
    rows = [
        row(run="r_norm", receiver=1, sender=2, t_rcv=0),
        row(run="r_norm", receiver=3, sender=2, t_rcv=1),
        row(run="r_att", receiver=1, sender=2, t_rcv=0),
        row(run="r_att", receiver=3, sender=2, t_rcv=1, attacker=1),           # one replay among benign
        row(run="r_mix", receiver=1, sender=2, t_rcv=0, attacker=1, attack_type="data_replay"),
        row(run="r_mix", receiver=3, sender=4, t_rcv=1, attacker=1, attack_type="constant_position_offset"),
    ]
    graphs, _, _ = build(rows)
    by_run = {g.run: g for g in graphs}
    assert by_run["r_norm"].label == "normal" and by_run["r_norm"].valid
    assert by_run["r_att"].label == "data_replay" and by_run["r_att"].label_id == 3
    assert by_run["r_att"].attack_types == ("data_replay",)
    mix = by_run["r_mix"]
    assert not mix.valid and mix.label is None and mix.label_id is None
    assert mix.exclusion_reason == "multiple_attack_types"
    assert mix.stats is None
    assert set(mix.attack_types) == {"constant_position_offset", "data_replay"}


def test_attack_labels_must_agree_with_attacker_flag():
    with pytest.raises(ValueError):
        message_attack_types(pd.DataFrame({"attacker": [0, 1], "attack_type": ["normal", "normal"]}))
    assert message_attack_types(pd.DataFrame({"attacker": [0, 1]})).tolist() == ["normal", "data_replay"]
    with pytest.raises(ValueError):
        message_attack_types(pd.DataFrame({"attacker": [0, 2]}))
    with pytest.raises(ValueError):
        message_attack_types(pd.DataFrame({"attacker": [0, 1], "attack_type": ["normal", "mystery"]}))


# ----------------------------------------------------------------- missing and invalid values

def test_non_finite_values_are_imputed_to_train_mean_and_counted():
    rows = [
        row(run="r_nan", receiver=2, sender=1, t_rcv=0, pos=(4.0, 0.0), spd=2.0, hed=0.0),
        row(run="r_nan", receiver=3, sender=1, t_rcv=1, pos=(4.0, 0.0), spd=float("nan"), hed=0.0),
    ]
    g = build(rows)[0][0]
    assert g.valid
    assert g.n_imputed_values == 2                          # speed_x and speed_y of the NaN row
    # Sender 1's last row (time order) is the NaN row: speed cells become the mean (0 here).
    np.testing.assert_allclose(g.X[g.node_map["1"]], [4, 0, 0, 0, 0, 0, 0, 4])
    assert np.isfinite(g.stats).all()


def test_message_scaler_fit_ignores_other_splits_and_self_messages():
    train_rows = [
        row(split="Train", run="a", receiver=1, sender=2, t_rcv=0, pos=(1.0, 0.0)),
        row(split="Train", run="a", receiver=3, sender=2, t_rcv=1, pos=(3.0, 0.0)),
        row(split="Train", run="a", receiver=2, sender=2, t_rcv=2, pos=(999.0, 0.0)),   # self: ignored
    ]
    val_rows = [row(split="Validation", run="a", receiver=1, sender=2, t_rcv=0, pos=(1e6, 0.0))]
    small = fit_message_scaler(windowed(train_rows)[0])
    with_validation = fit_message_scaler(windowed(train_rows + val_rows)[0])
    np.testing.assert_allclose(small.mean_, with_validation.mean_)
    np.testing.assert_allclose(small.scale_, with_validation.scale_)
    assert small.mean_[0] == pytest.approx(2.0)
    assert small.scale_[0] == pytest.approx(np.sqrt(2.0))  # sample SD (ddof=1), matching the reference scaler


def test_message_scaler_floors_constant_columns_and_imputes_nan_to_mean():
    raw = np.column_stack([np.arange(5.0)] + [np.full(5, 7.0)] * 7)
    sc = MessageScaler().fit(raw)
    assert np.all(sc.scale_[1:] == 1.0)
    Z, bad = sc.transform(np.array([[np.nan] + [7.0] * 7]))
    assert bad.tolist() == [[True] + [False] * 7]
    assert Z[0, 0] == 0.0
    with pytest.raises(ValueError):
        MessageScaler().fit(np.ones((1, 8)))
    with pytest.raises(RuntimeError):
        MessageScaler().transform(np.ones((1, 8)))


# ----------------------------------------------------------------- keys and joins

@pytest.mark.parametrize("value, expected", [
    (12, "12"), (12.0, "12"), (np.int64(12), "12"), (" 12 ", "12"), ("veh_12", "veh_12"),
])
def test_normalize_key(value, expected):
    assert normalize_key(value) == expected


@pytest.mark.parametrize("value", [None, float("nan"), "   "])
def test_normalize_key_rejects_missing(value):
    with pytest.raises(ValueError):
        normalize_key(value)


def test_integer_sender_and_string_receiver_map_to_one_node():
    rows = [
        row(run="r_key", receiver="13", sender=12, t_rcv=0),
        row(run="r_key", receiver="12", sender=13, t_rcv=1),
    ]
    g = build(rows)[0][0]
    assert set(g.node_map) == {"12", "13"}
    assert g.n_nodes == 2 and g.n_non_self_edges == 2


def test_sender_alias_is_not_a_node_key():
    rows = [
        row(run="r_alias", receiver=1, sender=5, t_rcv=0, alias=7),
        row(run="r_alias", receiver=2, sender=5, t_rcv=1, alias=9),
    ]
    g = build(rows)[0][0]
    assert g.n_nodes == 3
    assert set(g.node_map) == {"5", "1", "2"}


def test_inputs_must_join_exactly():
    rows = [row(run="r_join", receiver=1, sender=2, t_rcv=0), row(run="r_join", receiver=3, sender=2, t_rcv=1)]
    obs, win = windowed(rows)
    wrong_count = win.copy()
    wrong_count["message_count"] = 1
    with pytest.raises(ValueError):
        build_graphs(obs, wrong_count, IDENTITY)
    orphan = obs.copy()
    orphan.loc[0, "window_id"] = "not/a/window"
    with pytest.raises(ValueError):
        build_graphs(orphan, win, IDENTITY)
    dup = pd.concat([win, win.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError):
        build_graphs(obs, dup, IDENTITY)


def test_role2_agreement_reports_self_message_attack_difference():
    rows = [
        row(run="r_cmp", receiver=2, sender=1, t_rcv=0),                      # benign retained message
        row(run="r_cmp", receiver=1, sender=1, t_rcv=1, attacker=1),          # self-message with an attack
    ]
    obs, win = windowed(rows)
    graphs = build_graphs(obs, win, IDENTITY)
    idx = graph_index_table(graphs)
    report = role2_agreement(idx)
    assert report["windows_compared"] == 1
    assert report["valid_flag_mismatches"] == 0
    assert report["label_mismatches_on_windows_valid_in_both"] == 1   # Data Preparation says Data Replay, Graph Construction normal


def test_key_overlap_report_is_marked_unconfirmed():
    obs, _ = windowed(four_message_window())
    report = key_overlap_report(obs)
    assert report["confirmed"] is False
    assert report["contract"] == P0_NODE_KEYS.name
    assert report["receiver_keys_seen_as_sender"] == 1.0
    assert report["self_messages"] == 0


# ----------------------------------------------------------------- shapes, tables, traceability

def test_raw_physical_matrix_equals_role4_physical_matrix():
    rng = np.random.default_rng(0)
    n = 60
    df = pd.DataFrame({
        "sender_pos_x": rng.uniform(0, 3000, n), "sender_pos_y": rng.uniform(0, 10, n),
        "sender_spd": rng.uniform(0, 35, n), "sender_acl": rng.uniform(-3, 3, n),
        "sender_hed": rng.uniform(0, 360, n), "receiver_pos_x": rng.uniform(0, 3000, n),
        "receiver_pos_y": rng.uniform(0, 10, n),
    })
    np.testing.assert_allclose(raw_physical_matrix(df), role4_physical_matrix(df), rtol=0, atol=1e-12)
    assert PHYSICAL_VARIABLES == ROLE4_VARIABLES


def test_graph_shapes_and_finiteness_on_synthetic_run():
    obs, win = windowed(simulate_dataset(seed=0))
    graphs = build_graphs(obs, win, fit_message_scaler(obs))
    valid = [g for g in graphs if g.valid]
    assert len(valid) > 50
    for g in valid:
        n = g.n_nodes
        assert g.X.shape == (n, 8) and g.A.shape == (n, n)
        assert g.edge_index.shape == (2, g.n_non_self_edges + n)
        assert np.isfinite(g.X).all() and np.isfinite(g.A).all()
        assert g.stats.shape == (34,) and np.isfinite(g.stats).all()
        assert len(g.node_map) == n


def test_trace_and_tables_are_consistent():
    obs, win = windowed(simulate_dataset(seed=1))
    graphs = build_graphs(obs, win, fit_message_scaler(obs))
    trace = message_trace(obs)
    assert len(trace) == len(obs)
    assert set(trace["window_id"]) <= set(win["window_id"])
    per_window = trace.groupby("window_id").size()
    for g in graphs:
        assert g.n_messages_raw == per_window[g.window_id]
    idx = graph_index_table(graphs)
    assert list(idx.columns) == list(GRAPH_INDEX_COLUMNS)
    assert idx["valid"].dtype == bool
    stats = graph_stats_matrix(graphs)
    assert stats.shape == (len(graphs), 34)
    for i, g in enumerate(graphs):
        if g.valid:
            np.testing.assert_allclose(stats[i], g.stats)
        else:
            assert np.isnan(stats[i]).all()
    assert STAT_NAMES[33] == "graph_density"
