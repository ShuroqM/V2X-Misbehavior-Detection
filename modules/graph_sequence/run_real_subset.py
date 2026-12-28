"""Graph Construction on the real InTAS highway_2 Data Replay subset.

    python run_real_subset.py --data-root <folder with Train/, Validation/, Test/ holding the JSON files>

Runs the Data Preparation loader (vendored, unchanged), both window conventions, the Graph Construction pipeline, and the
checks that the handoffs ask for. Writes reports and tables to real_output/.

Window conventions:
  audit    Data Preparation audit mode: origin = minimum rcvTime of each (split, run).
  floored  origin = minimum rcvTime floored to a whole second, per (split, run). This follows the
           authors' code style, as described in Classification's real_data_check.md.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
for p in (ROOT, ROOT / "vendor_data_preparation", ROOT / "vendor_classification"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import loader  # noqa: E402  (Data Preparation loader, vendored unchanged)
from windowing import WINDOW_NS, create_windows  # noqa: E402  (Data Preparation windowing, vendored unchanged)
from graph_builder import (  # noqa: E402
    build_graphs, fit_message_scaler, graph_index_table, graph_stats_matrix, key_overlap_report, role2_agreement,
)
from graph_statistics import fit_stat_scaler  # noqa: E402
from sequence_builder import build_sequences, expected_sequence_count  # noqa: E402

SPLITS = ["Train", "Validation", "Test"]
EXPECTED_MESSAGES = {"Train": 37701, "Validation": 17977, "Test": 44259}   # Data Preparation validation summary
ROLE4_CHECKPOINTS = {
    "audit": {"Validation": {"windows": 1581, "gaps": 15, "sequences": 1452}},
    "floored": {"Validation": {"windows": 1575, "gaps": 15, "sequences": 1447}},
}


def load_messages(data_root):
    loader.DATA_PATH = Path(data_root)
    parts = {s: loader.load_split(s) for s in SPLITS}
    for s in SPLITS:
        if len(parts[s]) != EXPECTED_MESSAGES[s]:
            raise SystemExit(f"{s}: {len(parts[s])} observations, expected {EXPECTED_MESSAGES[s]}")
    return pd.concat(parts.values(), ignore_index=True)


def audit_windows(messages):
    return create_windows(messages, mode="audit")


def floored_windows(messages):
    obs_parts, win_parts = [], []
    for _, group in messages.groupby(["split", "run"], sort=True):
        origin = int(group["rcvTime"].min()) // WINDOW_NS * WINDOW_NS
        obs, win = create_windows(group, mode="paper", reference_ns=origin)
        obs_parts.append(obs)
        win_parts.append(win)
    return pd.concat(obs_parts, ignore_index=True), pd.concat(win_parts, ignore_index=True)


def run_pipeline(observations, windows):
    scaler = fit_message_scaler(observations)
    graphs = build_graphs(observations, windows, scaler)
    index = graph_index_table(graphs)
    raw_stats = graph_stats_matrix(graphs)
    stat_scaler = fit_stat_scaler(index, raw_stats)
    sequences = build_sequences(index, stat_scaler.transform(raw_stats))
    if not np.isfinite(sequences.stats).all():
        raise RuntimeError('non-finite values in kept sequence statistics')
    return scaler, graphs, index, sequences


def per_split_summary(index, sequences):
    rows = {}
    for split, part in index.groupby("split"):
        sub = part.reset_index(drop=True)
        expected, _ = expected_sequence_count(sub)
        rows[split] = {
            "windows": int(len(sub)),
            "valid": int(sub["valid"].sum()),
            "time_gap_windows": int(
                (sub.sort_values(["run", "window_index"]).groupby("run")["window_index"].diff() > 1).sum()
            ),
            "expected_sequences": expected,
            "kept_sequences": int((sequences.table["split"] == split).sum()),
            "excluded_sequences": int((sequences.excluded["split"] == split).sum()) if not sequences.excluded.empty else 0,
        }
    return rows


def checkpoint_results(convention, per_split):
    out = {}
    for split, want in ROLE4_CHECKPOINTS[convention].items():
        got = per_split[split]
        out[split] = {
            k: {"expected": v, "got": got[name], "match": got[name] == v}
            for k, (v, name) in {
                "windows": (want["windows"], "windows"),
                "gaps": (want["gaps"], "time_gap_windows"),
                "sequences": (want["sequences"], "kept_sequences"),
            }.items()
        }
    return out


def namespace_evidence(messages, max_dt_ns=200_000_000):
    """Does a receiver's own log agree with the broadcasts sent under the same id?

    For each id that is both a receiver file and a sender, pair every broadcast with the nearest
    own-log row in time, keeping pairs within 0.2 s, and take the median distance between
    receiver.pos (own log) and sender.pos (broadcast). Small medians for most ids support one shared
    identity space. A control (different ids) sits near 2 km on this subset.
    """
    own = messages[["receiver_id", "rcvTime", "receiver_pos_x", "receiver_pos_y"]].rename(
        columns={"receiver_id": "id", "rcvTime": "t", "receiver_pos_x": "x", "receiver_pos_y": "y"})
    sent = messages[["sender_id", "sendTime", "sender_pos_x", "sender_pos_y"]].rename(
        columns={"sender_id": "id", "sendTime": "t", "sender_pos_x": "x", "sender_pos_y": "y"})
    own_by_id = {k: g.sort_values("t") for k, g in own.groupby("id")}
    medians, ids_seen = [], 0
    for vid, s in sent.groupby("id"):
        o = own_by_id.get(vid)
        if o is None or len(o) < 5:
            continue
        ids_seen += 1
        ot = o["t"].to_numpy()
        st = s.sort_values("t")["t"].to_numpy()
        sx = s.sort_values("t")["x"].to_numpy()
        sy = s.sort_values("t")["y"].to_numpy()
        idx = np.searchsorted(ot, st).clip(1, len(ot) - 1)
        prev = idx - 1
        pick = np.where(np.abs(ot[prev] - st) < np.abs(ot[idx] - st), prev, idx)
        close = np.abs(ot[pick] - st) <= max_dt_ns
        if close.sum() < 5:
            continue
        d = np.hypot(o["x"].to_numpy()[pick] - sx, o["y"].to_numpy()[pick] - sy)
        medians.append(float(np.median(d[close])))
    m = np.array(medians)
    return {
        "ids_with_own_log": ids_seen,
        "ids_compared": int(m.size),
        "share_ids_median_gap_below_1m": round(float((m < 1.0).mean()), 4) if m.size else None,
        "median_of_per_id_medians_m": round(float(np.median(m)), 3) if m.size else None,
        "p90_of_per_id_medians_m": round(float(np.percentile(m, 90)), 2) if m.size else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", default=str(ROOT / "real_output"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    messages = load_messages(args.data_root)
    print(f"Loaded {len(messages)} observations (Data Preparation loader counts match the validation summary).")
    report = {
        "messages": int(len(messages)),
        "namespace_evidence": namespace_evidence(messages),
        "key_contract": key_overlap_report(messages),
    }
    print("Namespace evidence:", report["namespace_evidence"])

    for convention, builder in (("audit", audit_windows), ("floored", floored_windows)):
        observations, windows = builder(messages)
        scaler, graphs, index, sequences = run_pipeline(observations, windows)
        per_split = per_split_summary(index, sequences)
        section = {
            "windows": int(len(windows)),
            "valid_windows": int(index["valid"].sum()),
            "imputed_values": int(index["n_imputed_values"].sum()),
            "self_messages_dropped": int(index["n_self_messages_dropped"].sum()),
            "per_split": per_split,
            "sequence_report": sequences.report,
            "role2_agreement": role2_agreement(index),
            "checkpoints_vs_role4": checkpoint_results(convention, per_split),
            "scaler_mean_message": scaler.mean_.round(6).tolist(),
        }
        report[convention] = section
        print(f"\n[{convention}] windows {section['windows']} valid {section['valid_windows']} "
              f"imputed {section['imputed_values']}")
        for split, row in per_split.items():
            print(f"  {split:<10} {row}")
        print("  checkpoints:", json.dumps(section["checkpoints_vs_role4"]["Validation"]))
        print("  role2 agreement:", section["role2_agreement"])
        print("  sequence checks:", sequences.report["checks"], "kept", sequences.report["kept"],
              "excluded", sequences.report["excluded_multiple_attack_types"])

        folder = out / convention
        folder.mkdir(parents=True, exist_ok=True)
        index.to_csv(folder / "graph_index.csv", index=False)
        sequences.table.to_csv(folder / "sequences_kept.csv", index=False)
        sequences.excluded.to_csv(folder / "sequences_excluded.csv", index=False)

    (out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    print(f"\nWrote {out / 'report.json'}")


if __name__ == "__main__":
    main()
