"""Independent cross-check of the handoff outputs (for Mostafa). Shares no code with the builders.

    python independent_check.py --standardized-dir <role2>/standardized --role2-root <role2> --handoff handoff

It reads only Data Preparation files (standardized parquet, Data Preparation window tables) and the handoff outputs, and
recomputes, with plain pandas and numpy:
  1. the window assignment, from Data Preparation's own message->window tables (not from Graph Construction's windowing);
  2. the 34 statistics of every window, from the standardized columns (sample std, ddof 1; log(1+M);
     distinct directed non-self edges over N(N-1));
  3. the second-stage scaler (valid Train graphs, sample std, floor 1e-6);
  4. every stride-1 sequence in each run, by a sliding loop over consecutive valid windows;
  5. the ten-window sequence statistics.
The result is written to <handoff>/independent_check.json. Exit status 1 if any check fails.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WINDOW_NS = 1_000_000_000
PHYS = ["position_x", "position_y", "speed_x", "speed_y", "acceleration_x", "acceleration_y", "heading", "distance"]
SPLIT_FILE = {"Train": "train", "Validation": "validation", "Test": "test"}
ROLE2_KIND = {"audit": ("windowing", "audit"), "floored": ("paper_windowing", "paper")}
TOL = 1e-9
SEQ_LEN = 10
MAX_STEP_NS = 1_500_000_000


def window_index_from_time(rcv_time, run_min_rcv, convention):
    """Window index from rcvTime alone. audit: origin = min rcvTime of the run. floored: origin = that minimum
    floored to a whole second. Written here from the definitions, not taken from Graph Construction's windowing."""
    origin = run_min_rcv if convention == "audit" else (run_min_rcv // WINDOW_NS) * WINDOW_NS
    return (rcv_time - origin) // WINDOW_NS


def role2_membership(role2_root, split, convention):
    folder, kind = ROLE2_KIND[convention]
    m = pd.read_parquet(Path(role2_root) / folder / f"{SPLIT_FILE[split]}_{kind}_messages.parquet",
                        columns=["run", "receiver_file", "source_row", "window_index"])
    return m


def stats_for_window(z, sender, receiver):
    """34 statistics from one window's standardized rows (independent implementation)."""
    m = len(z)
    nodes = set(sender) | set(receiver)
    n = len(nodes)
    edges = {(s, r) for s, r in zip(sender, receiver) if s != r}
    std = z.std(axis=0, ddof=1) if m > 1 else np.zeros(len(PHYS))
    return np.concatenate([z.mean(axis=0), std, z.min(axis=0), z.max(axis=0),
                           [np.log(1 + m), len(edges) / max(n * (n - 1), 1)]]), n, len(edges)


def check_convention(std_msgs, role2_root, handoff, convention, failures):
    idx = pd.read_csv(handoff / convention / "graph_index.csv")
    npz = np.load(handoff / convention / "graph_stats_raw_34.npz", allow_pickle=True)
    stats_by_id = dict(zip(npz["graph_id"].tolist(), npz["stats"]))
    scaler = json.loads((handoff / convention / "stat_scaler.json").read_text())
    seq_idx = pd.read_csv(handoff / convention / "sequence_index.csv.gz")
    seq_npz = np.load(handoff / convention / "sequence_stats_34.npz", allow_pickle=True)
    seq_stats_by_id = dict(zip(seq_npz["sequence_id"].tolist(), seq_npz["stats"]))
    result = {"windows": 0, "max_abs_stat_diff": 0.0, "window_mismatch": 0, "sequence_count_recomputed": 0,
              "sequence_count_handoff": int(len(seq_idx)), "max_abs_sequence_stat_diff": 0.0,
              "scaler_max_abs_diff": 0.0}

    # 1-2. statistics per window, membership from Data Preparation
    rows = []
    for split in ["Train", "Validation", "Test"]:
        s = std_msgs[std_msgs["split"] == split].copy()
        s["run_min_rcv"] = s.groupby("run")["rcvTime"].transform("min").astype("int64")
        s["window_index"] = window_index_from_time(s["rcvTime"].astype("int64"), s["run_min_rcv"], convention)
        # cross-check against Data Preparation's own membership: a constant shift per run is allowed (paper mode uses a
        # fixed reference per split), anything else is a failure
        mem = role2_membership(role2_root, split, convention)
        joined = s[["run", "receiver_file", "source_row", "window_index"]].merge(
            mem, on=["run", "receiver_file", "source_row"], how="left", suffixes=("", "_role2"), validate="one_to_one")
        if joined["window_index_role2"].isna().any():
            failures.append(f"{convention} {split}: observations without a Data Preparation window")
        shift = joined["window_index_role2"] - joined["window_index"]
        if (shift.groupby(joined["run"]).nunique() != 1).any():
            failures.append(f"{convention} {split}: Data Preparation window shift is not constant within a run")
        for (run, wi), w in s.groupby(["run", "window_index"], sort=True):
            wid = f"{split}/{run}/{convention}/{int(wi)}"
            z = w[PHYS].to_numpy(dtype=float)
            stats, n, e = stats_for_window(z, w["sender_id"].tolist(), w["receiver_id"].tolist())
            rows.append((wid, split, run, int(wi), stats, n, e, len(w)))
    recomputed = {r[0]: r for r in rows}
    result["windows"] = len(recomputed)
    for _, r in idx.iterrows():
        wid = r["graph_id"]
        if wid not in recomputed:
            result["window_mismatch"] += 1
            continue
        _, split, run, wi, stats, n, e, m = recomputed[wid]
        if (int(r["n_nodes"]) != n or int(r["n_non_self_edges"]) != e or int(r["n_messages"]) != m
                or int(r["window_index"]) != wi):
            result["window_mismatch"] += 1
            continue
        if bool(r["valid"]):
            d = float(np.max(np.abs(stats_by_id[wid] - stats)))
            result["max_abs_stat_diff"] = max(result["max_abs_stat_diff"], d)
    if len(recomputed) != len(idx):
        failures.append(f"{convention}: recomputed {len(recomputed)} windows, handoff has {len(idx)}")
    if result["window_mismatch"]:
        failures.append(f"{convention}: {result['window_mismatch']} window rows disagree (topology or index)")
    if result["max_abs_stat_diff"] > TOL:
        failures.append(f"{convention}: statistics differ by {result['max_abs_stat_diff']}")

    # 3. second-stage scaler from valid Train graphs
    tr = idx[(idx["split"] == "Train") & idx["valid"].astype(bool)]
    X = np.stack([stats_by_id[g] for g in tr["graph_id"]])
    mu = X.mean(axis=0)
    sd = X.std(axis=0, ddof=0)
    sc = np.where(sd < 1e-6, 1.0, sd)
    result["scaler_max_abs_diff"] = float(max(np.max(np.abs(mu - np.array(scaler["mean"]))),
                                              np.max(np.abs(sc - np.array(scaler["scale"])))))
    if result["scaler_max_abs_diff"] > TOL:
        failures.append(f"{convention}: second-stage scaler differs by {result['scaler_max_abs_diff']}")

    # 4-5. sequences by a sliding loop over consecutive valid windows
    expected = set()
    for (split, run, scen), part in idx.sort_values(["split", "run", "window_index"]).groupby(
            ["split", "run", "scenario"], sort=True):
        ids = part["graph_id"].tolist()
        valid = part["valid"].astype(bool).tolist()
        starts = part["window_start_ns"].tolist()
        wis = part["window_index"].tolist()
        run_seg = []
        for i, (g, v) in enumerate(zip(ids, valid)):
            if not v:
                run_seg = []
                continue
            if run_seg and (wis[i] - wis[i - 1] != 1 or starts[i] - starts[i - 1] > MAX_STEP_NS):
                run_seg = []
            run_seg.append(i)
            if len(run_seg) >= SEQ_LEN:
                window = [ids[j] for j in run_seg[-SEQ_LEN:]]
                expected.add(f"seq|{window[0]}")
                # check sequence statistics against the handoff tensor
                want = np.stack([stats_by_id[w] for w in window])
                # scale with the handoff scaler parameters (independent of Graph Construction's scaler code)
                want = (want - np.array(scaler["mean"])) / np.array(scaler["scale"])
                got = seq_stats_by_id.get(f"seq|{window[0]}")
                if got is None:
                    failures.append(f"{convention}: sequence starting {window[0]} missing from handoff")
                else:
                    d = float(np.max(np.abs(got - want)))
                    result["max_abs_sequence_stat_diff"] = max(result["max_abs_sequence_stat_diff"], d)
    result["sequence_count_recomputed"] = len(expected)
    handoff_ids = set(seq_idx["sequence_id"])
    if expected != handoff_ids:
        failures.append(f"{convention}: sequence_id sets differ ({len(expected ^ handoff_ids)} ids)")
    if len(expected) != len(seq_idx):
        failures.append(f"{convention}: recomputed {len(expected)} sequences, handoff has {len(seq_idx)}")
    if result["max_abs_sequence_stat_diff"] > TOL:
        failures.append(f"{convention}: sequence statistics differ by {result['max_abs_sequence_stat_diff']}")
    return result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--standardized-dir", required=True)
    ap.add_argument("--role2-root", required=True)
    ap.add_argument("--handoff", default="handoff")
    args = ap.parse_args(argv)
    std_dir, role2, handoff = Path(args.standardized_dir), Path(args.role2_root), Path(args.handoff)

    parts = []
    for split in SPLIT_FILE:
        df = pd.read_parquet(std_dir / f"{SPLIT_FILE[split]}_standardized.parquet",
                             columns=["split", "scenario", "run", "receiver_file", "receiver_id",
                                      "source_row", "sender_id", "rcvTime"] + PHYS)
        parts.append(df)
    std_msgs = pd.concat(parts, ignore_index=True)

    failures, out = [], {}
    for convention in ["audit", "floored"]:
        out[convention] = check_convention(std_msgs, role2, handoff, convention, failures)
    out["failures"] = failures
    out["status"] = "PASS" if not failures else "FAIL"
    (handoff / "independent_check.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
