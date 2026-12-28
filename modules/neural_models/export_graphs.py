"""Export Graph Construction's real graphs to one compact file the GAT trainer reads.

Reads Data Preparation's approved standardized inputs, builds the graphs with Graph Construction's own code
(unchanged), and writes for one window convention:
  graphs_<convention>.npz
    graph_id [G]        strings, Graph Construction's stable ids (split/run/convention/window_index)
    split [G], scenario [G]
    label_id [G]        0 normal, 1 CPO, 2 CSO, 3 data replay (-1 for invalid graphs)
    valid [G]           bool
    n_nodes [G], n_edges [G]            edges include self-loops
    node_offsets [G+1], edge_offsets [G+1]
    X [sum N, 8]        standardized node features (Data Preparation manifest), concatenated
    edge_index [2, sum E]  LOCAL node indices; row 0 = sender, row 1 = receiver; self-loops included
    stats_raw [G, 34]   Graph Construction's raw message-standardized statistics (NaN if invalid)
Usage:
  python export_graphs.py --standardized-dir <role2>/standardized --role2-root <role2> --out graphs
"""
import argparse, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "graph_sequence"))
sys.path.insert(0, str(HERE.parent / "graph_sequence" / "vendor_data_preparation"))

import run_approved_pipeline as rap                       # noqa: E402  (Graph Construction's code, unchanged)
from approved_input import load_approved_messages          # noqa: E402
from graph_builder import build_graphs, graph_index_table, graph_stats_matrix  # noqa: E402


def export(standardized_dir, role2_root, convention, out_dir):
    messages, approved = load_approved_messages(standardized_dir)
    messages = rap.attach_attack_type(messages)
    obs, win = rap.build_windows(messages, convention)
    win, _ = rap.check_against_role2(obs, win, convention, role2_root)
    win = rap.use_role2_window_labels(win)
    graphs = build_graphs(obs, win, approved)
    index = graph_index_table(graphs)
    stats = graph_stats_matrix(graphs)

    G = len(graphs)
    n_nodes = np.array([g.n_nodes if g.valid else 0 for g in graphs], dtype=np.int64)
    n_edges = np.array([g.edge_index.shape[1] if g.valid else 0 for g in graphs], dtype=np.int64)
    node_off = np.concatenate([[0], np.cumsum(n_nodes)])
    edge_off = np.concatenate([[0], np.cumsum(n_edges)])
    X = np.zeros((node_off[-1], 8), dtype=np.float32)
    E = np.zeros((2, edge_off[-1]), dtype=np.int64)
    for i, g in enumerate(graphs):
        if g.valid:
            X[node_off[i]:node_off[i + 1]] = g.X
            E[:, edge_off[i]:edge_off[i + 1]] = g.edge_index
    label_id = np.array([g.label_id if (g.valid and g.label_id is not None) else -1 for g in graphs], dtype=np.int64)
    ids = np.array([g.window_id for g in graphs])
    assert (ids == index["graph_id"].to_numpy()).all(), "graph order differs from Graph Construction's graph_index"
    assert (stats.shape == (G, 34))
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    path = out / f"graphs_{convention}.npz"
    np.savez_compressed(path, graph_id=ids, split=index["split"].to_numpy().astype(str),
                        scenario=index["scenario"].to_numpy().astype(str), label_id=label_id,
                        valid=np.array([g.valid for g in graphs]), n_nodes=n_nodes, n_edges=n_edges,
                        node_offsets=node_off, edge_offsets=edge_off, X=X, edge_index=E, stats_raw=stats)
    print(f"[{convention}] wrote {path}: {G} graphs, {int(n_nodes.sum())} nodes, {int(n_edges.sum())} edges")
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--standardized-dir", required=True)
    ap.add_argument("--role2-root", required=True)
    ap.add_argument("--convention", default="floored", choices=["audit", "floored"])
    ap.add_argument("--out", default="graphs")
    a = ap.parse_args()
    export(a.standardized_dir, a.role2_root, a.convention, a.out)
