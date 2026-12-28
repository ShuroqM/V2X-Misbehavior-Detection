"""Graph Construction on Data Preparation's approved inputs: four scenarios x three splits, using the approved floored window convention.

    python run_approved_pipeline.py --standardized-dir <role2>/standardized --role2-root <role2>
        [--raw-json-root <role2>]   optional: raw receiver logs, used only for the node-key diagnostic

Inputs (none are re-derived here):
  * standardized/manifest.json, physical_scaler.npz, {train,validation,test}_standardized.parquet
    (approved_input.py verifies hashes and the standardization before anything is used);
  * windowing/ and paper_windowing/ parquet files from Data Preparation, used only as an independent cross-check
    of the window assignment, validity and Data Preparation labels.

Canonical production window convention: floored. Audit mode is retained only for historical diagnostics and tests.
  audit    origin = minimum rcvTime of each (split, run)                 (Data Preparation audit mode)
  floored  origin = minimum rcvTime floored to a whole second, per (split, run)
           (the MATLAB reference computes t0 = floor(min timestamp) per scenario)

Outputs per convention under <out>/<convention>/:
  graph_index.csv              one row per window: graph_id, split, run, scenario, window, validity, label, counts
  graph_stats_raw_34.npz       graph_id, stats [G, 34] (message-standardized; NaN for invalid windows)
  stat_scaler.json             second-stage scaler (fitted on valid Train graphs), 34 means and scales
  sequence_index.csv.gz        kept sequences: sequence_id, split, run, scenario, 10 graph_ids (';'-joined), label
  sequences_excluded.csv       label-excluded sequences with reasons
  sequence_stats_34.npz        sequence_id, stats [K, 10, 34] (second-stage scaled)
and <out>/report.json with inputs, checks, exclusions and cross-checks.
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

from windowing import WINDOW_NS, create_windows  # noqa: E402  (Data Preparation windowing, vendored unchanged)
from approved_input import SCENARIO_CLASS, load_approved_messages, sha256_file  # noqa: E402
from contracts import P0_NODE_KEYS, SEQ_LEN, TRAIN  # noqa: E402
from graph_builder import (  # noqa: E402
    build_graphs, graph_index_table, graph_stats_matrix, key_overlap_report, role2_agreement,
)
from graph_statistics import STAT_NAMES, fit_stat_scaler  # noqa: E402
from sequence_builder import build_sequences, expected_sequence_count  # noqa: E402
from consistency_features import build_consistency, sequence_feature_names  # noqa: E402

SPLITS = ["Train", "Validation", "Test"]
SPLIT_FILES = {"Train": "train", "Validation": "validation", "Test": "test"}
CONVENTIONS = ["floored"]
# Data Preparation window origin for paper mode (fixed per split, in ns). Used only to read Data Preparation's paper files.
ROLE2_REFERENCE_NS = {"Train": 3600 * WINDOW_NS, "Validation": 12600 * WINDOW_NS, "Test": 7200 * WINDOW_NS}
ROLE2_CLASS_TO_LABEL = {"Normal": "normal", "CPO": "constant_position_offset",
                        "CSO": "constant_speed_offset", "Replay": "data_replay"}
ROLE2_FILES = {
    "audit": ("windowing", "audit"),
    "floored": ("paper_windowing", "paper"),     # Data Preparation paper mode: fixed reference per split
}


def attach_attack_type(messages):
    """Attack class per observation, from the validated scenario (approved_input checks it against class_id)."""
    attack = messages["attacker"].astype(int).eq(1)
    types = messages["scenario"].map(SCENARIO_CLASS).astype(object)
    messages["attack_type"] = np.where(attack, types, "normal")
    return messages


def build_windows(messages, convention):
    """Data Preparation windowing (vendored) with origins chosen by convention. Window ids use the convention name."""
    if convention == "audit":
        obs, win = create_windows(messages, mode="audit")
    elif convention == "floored":
        obs_parts, win_parts = [], []
        for (_, _), group in messages.groupby(["split", "run"], sort=True):
            origin = int(group["rcvTime"].min()) // WINDOW_NS * WINDOW_NS
            o, w = create_windows(group, mode="paper", reference_ns=origin)
            obs_parts.append(o)
            win_parts.append(w)
        obs = pd.concat(obs_parts, ignore_index=True)
        win = pd.concat(win_parts, ignore_index=True)
    else:
        raise ValueError(convention)
    obs = obs.copy()
    obs["window_mode"] = convention
    obs["window_id"] = (obs["split"] + "/" + obs["run"] + "/" + convention + "/" + obs["window_index"].astype(str))
    win = win.copy()
    win["mode"] = convention
    win["window_id"] = (win["split"] + "/" + win["run"] + "/" + convention + "/" + win["window_index"].astype(str))
    if not win["window_id"].is_unique:
        raise ValueError("window ids are not unique")
    return obs, win


def check_against_role2(obs, win, convention, role2_root):
    """Compare Graph Construction's window assignment, validity and class with Data Preparation's own tables. Returns (win, report)."""
    folder, kind = ROLE2_FILES[convention]
    base = Path(role2_root) / folder
    report = {"convention": convention, "per_split": {}}
    win = win.copy()
    win["role2_label"] = None
    win["role2_valid_flag"] = None
    offsets_all = []
    for split in SPLITS:
        role2_msgs = pd.read_parquet(base / f"{split.lower()}_{kind}_messages.parquet",
                                     columns=["split", "run", "receiver_file", "source_row", "window_index"])
        role2_win = pd.read_parquet(base / f"{split.lower()}_{kind}_windows.parquet")
        ours = obs[obs["split"] == split][["run", "receiver_file", "source_row", "window_index"]]
        joined = ours.merge(role2_msgs[["run", "receiver_file", "source_row", "window_index"]],
                            on=["run", "receiver_file", "source_row"], suffixes=("", "_role2"), how="outer",
                            indicator=True)
        only_one = int((joined["_merge"] != "both").sum())
        joined = joined[joined["_merge"] == "both"]
        off = (joined["window_index_role2"] - joined["window_index"]).astype("int64")
        per_run = joined.assign(offset=off).groupby("run")["offset"].agg(["min", "max"])
        constant = bool((per_run["min"] == per_run["max"]).all())
        offsets_all.append(per_run["min"].to_dict())
        report["per_split"][split] = {
            "observations_compared": int(len(joined)),
            "observations_unmatched": only_one,
            "offset_per_run": {k: int(v) for k, v in per_run["min"].items()},
            "offset_constant_within_run": constant,
        }
        # Window-level comparison, on Data Preparation indices shifted by the run offset.
        role2_win = role2_win.copy()
        cls_names = role2_win["class_name"].map(lambda c: ROLE2_CLASS_TO_LABEL.get(c, c))
        role2_win["_label"] = cls_names
        for run, offset in per_run["min"].items():
            mask = (win["split"] == split) & (win["run"] == run)
            rows = win[mask]
            rw = role2_win[role2_win["run"] == run].set_index("window_index")
            target = rows["window_index"] + int(offset)
            found = target.isin(rw.index)
            win.loc[rows.index, "role2_label"] = [rw.at[t, "_label"] if f else None for t, f in zip(target, found)]
            win.loc[rows.index, "role2_valid_flag"] = [bool(rw.at[t, "valid"]) if f else None for t, f in zip(target, found)]
        report["per_split"][split]["windows_ours"] = int((win["split"] == split).sum())
        report["per_split"][split]["windows_role2"] = int(len(role2_win))
        report["per_split"][split]["windows_missing_in_role2"] = int(
            win[win["split"] == split]["role2_label"].isna().sum())

    # Label and validity agreement with Data Preparation (windows that exist in both).
    has = win["role2_label"].notna()
    report["valid_flag_mismatches"] = int(
        (win.loc[has, "valid"].astype(bool) != win.loc[has, "role2_valid_flag"].astype(bool)).sum())
    report["windows_compared"] = int(has.sum())
    return win, report


def use_role2_window_labels(win):
    """Window label for the graph table: the attack class this window carries (Data Preparation class name, mapped)."""
    win = win.copy()
    win["label"] = win["role2_label"].where(win["role2_label"].notna(), win["label"])
    return win


def scenario_summary(index, sequences):
    rows = []
    for (split, scenario), part in index.groupby(["split", "scenario"]):
        sub = part.sort_values(["run", "window_index"]).reset_index(drop=True)
        expected, _ = expected_sequence_count(sub)
        kept = sequences.table[(sequences.table["split"] == split) & (sequences.table["scenario"] == scenario)]
        excl = sequences.excluded[(sequences.excluded["split"] == split) & (sequences.excluded["scenario"] == scenario)] \
            if not sequences.excluded.empty else sequences.excluded
        rows.append({
            "split": split, "scenario": scenario,
            "windows": int(len(part)), "valid_windows": int(part["valid"].sum()),
            "time_gap_windows": int((sub.groupby("run")["window_index"].diff() > 1).sum()),
            "expected_sequences": expected, "kept_sequences": int(len(kept)),
            "excluded_sequences": int(len(excl)),
            "kept_label_counts": {k: int(v) for k, v in kept["label"].value_counts().items()},
        })
    return rows


def role2_window_totals(role2_root, convention):
    folder, kind = ROLE2_FILES[convention]
    out = {}
    for split in SPLITS:
        wins = pd.read_parquet(Path(role2_root) / folder / f"{split.lower()}_{kind}_windows.parquet")
        for (scenario, cls), part in wins.groupby(["scenario", "class_name"]):
            out[f"{split}|{scenario}|{cls}"] = {"windows": int(len(part)), "valid": int(part["valid"].sum())}
    return out


def transmission_identity(messages):
    """Data Preparation identity check, recomputed: is (split, run, sender_id, messageID) one transmission?"""
    key = ["split", "run", "sender_id", "messageID"]
    grouped = messages.groupby(key)["sendTime"].nunique()
    return {
        "unique_transmissions": int(len(grouped)),
        "transmissions_with_multiple_send_times": int((grouped > 1).sum()),
        "observations": int(len(messages)),
    }


def _own_logs(raw_root, split):
    """{receiver id: (sorted rcvTime ns, x, y)} from the Normal raw receiver logs of one split (diagnostic only)."""
    folder = Path(raw_root) / "InTAS_highway_2" / split
    own = {}
    if not folder.exists():
        return own
    for file in sorted(folder.rglob("*.json")):
        with open(file, encoding="utf-8") as f:
            msgs = json.load(f)
        t, xs, ys = [], [], []
        for m in msgs:
            x, y, _ = (float(v) for v in str(m["receiver"]["pos"]).split(","))
            t.append(int(m["rcvTime"]))
            xs.append(x)
            ys.append(y)
        order = np.argsort(np.asarray(t, dtype=np.int64), kind="stable")
        own[file.stem] = (np.asarray(t, dtype=np.int64)[order], np.asarray(xs)[order], np.asarray(ys)[order])
    return own


def namespace_on_normal(standardized_dir, raw_root, max_dt_ns=200_000_000):
    """Does each receiver's own log agree with the broadcasts sent under its id? Attack-free scenario only.

    Diagnostic only. Own-log positions come from the raw Normal receiver logs; broadcast positions are the raw
    sender positions stored beside the standardized columns. Neither is used for statistics. Only ids whose
    raw receiver log is present can be compared, so the sample is the raw subset supplied.
    """
    if raw_root is None:
        return {"status": "skipped (no --raw-json-root)"}
    out = {"status": "ok", "scope": "Normal scenario only (no attack messages)", "per_split": {}}
    for split in SPLITS:
        own = _own_logs(raw_root, split)
        if not own:
            continue
        df = pd.read_parquet(Path(standardized_dir) / f"{SPLIT_FILES[split]}_standardized.parquet",
                             columns=["scenario", "sender_id", "sendTime", "position_x_raw", "position_y_raw"])
        sent = df[df["scenario"] == "Normal"]
        ids_seen, medians = 0, []
        for vid, sg in sent.groupby("sender_id"):
            o = own.get(vid)
            if o is None or len(o[0]) < 5:
                continue
            ids_seen += 1
            ot, ox, oy = o
            sg = sg.sort_values("sendTime")
            st = sg["sendTime"].to_numpy(dtype=np.int64)
            idx = np.searchsorted(ot, st).clip(1, len(ot) - 1)
            prev = idx - 1
            pick = np.where(np.abs(ot[prev] - st) < np.abs(ot[idx] - st), prev, idx)
            close = np.abs(ot[pick] - st) <= max_dt_ns
            if close.sum() < 5:
                continue
            d = np.hypot(ox[pick] - sg["position_x_raw"].to_numpy(), oy[pick] - sg["position_y_raw"].to_numpy())
            medians.append(float(np.median(d[close])))
        m = np.array(medians)
        out["per_split"][split] = {
            "ids_with_own_log_and_broadcasts": ids_seen,
            "ids_compared": int(m.size),
            "share_ids_median_gap_below_1m": round(float((m < 1.0).mean()), 4) if m.size else None,
            "median_of_per_id_medians_m": round(float(np.median(m)), 3) if m.size else None,
            "p90_of_per_id_medians_m": round(float(np.percentile(m, 90)), 2) if m.size else None,
        }
    return out


def write_outputs(out_dir, index, raw_stats, stat_scaler, sequences, conv):
    out_dir.mkdir(parents=True, exist_ok=True)
    index.to_csv(out_dir / "graph_index.csv", index=False)
    np.savez_compressed(out_dir / "graph_stats_raw_34.npz",
                        graph_id=index["graph_id"].to_numpy(dtype=str),
                        stats=raw_stats, stat_names=np.array(STAT_NAMES))
    (out_dir / "stat_scaler.json").write_text(json.dumps({
        "convention": conv,
        "fitted_on": "valid Train graphs of this convention",
        "std": "sample (ddof=1); scale floor 1e-6 (divisor 1 when below)",
        "stat_names": list(STAT_NAMES),
        "mean": stat_scaler.mean_.tolist(),
        "scale": stat_scaler.scale_.tolist(),
    }, indent=2))
    seq = sequences.table.copy()
    seq["window_ids"] = seq["window_ids"].map(lambda t: ";".join(t))
    seq.to_csv(out_dir / "sequence_index.csv.gz", index=False, compression="gzip")
    exc = sequences.excluded.copy()
    if not exc.empty:
        exc["window_ids"] = exc["window_ids"].map(lambda t: ";".join(t))
    exc.to_csv(out_dir / "sequences_excluded.csv", index=False)
    np.savez_compressed(out_dir / "sequence_stats_34.npz",
                        sequence_id=sequences.table["sequence_id"].to_numpy(dtype=str),
                        stats=sequences.stats, stat_names=np.array(STAT_NAMES))


def write_consistency_outputs(out_dir, messages, obs, sequences, scaler_path):
    """Per-sender consistency features (consistency_features.py) for the same kept sequences, same row order."""
    wf, sf = build_consistency(messages, obs, sequences.table, scaler_path)
    if not np.isfinite(sf).all():
        raise RuntimeError("non-finite values in consistency features")
    np.savez_compressed(out_dir / "sequence_consistency_87.npz",
                        sequence_id=sequences.table["sequence_id"].to_numpy(dtype=str),
                        features=sf.astype("float32"), feature_names=np.array(sequence_feature_names()))
    wf.to_csv(out_dir / "window_consistency_29.csv.gz", compression="gzip")
    return {"sequences": int(sf.shape[0]), "features": int(sf.shape[1]), "windows": int(len(wf)),
            "note": "unscaled; fit any scaler on Train only; receiver position stand-in = receiver's own Normal-run broadcasts"}


def run_convention(messages, approved, role2_root, convention, out_dir, scaler_path=None):
    obs, win = build_windows(messages, convention)
    win, cmp_report = check_against_role2(obs, win, convention, role2_root)
    win = use_role2_window_labels(win)
    graphs = build_graphs(obs, win, approved)
    index = graph_index_table(graphs)
    raw_stats = graph_stats_matrix(graphs)
    stat_scaler = fit_stat_scaler(index, raw_stats)
    sequences = build_sequences(index, stat_scaler.transform(raw_stats))
    if not np.isfinite(sequences.stats).all():
        raise RuntimeError("non-finite values in kept sequence statistics")
    write_outputs(out_dir, index, raw_stats, stat_scaler, sequences, convention)
    consistency = None
    if scaler_path is not None:      # additive extension: existing outputs above are untouched
        consistency = write_consistency_outputs(out_dir, messages, obs, sequences, scaler_path)
    section = {
        "windows": int(len(index)),
        "valid_windows": int(index["valid"].sum()),
        "imputed_values": int(index["n_imputed_values"].sum()),
        "self_messages_dropped": int(index["n_self_messages_dropped"].sum()),
        "invalid_reasons": {k: int(v) for k, v in index.loc[~index["valid"], "exclusion_reason"].value_counts().items()},
        "role2_agreement": role2_agreement(index),
        "role2_window_cross_check": cmp_report,
        "per_scenario": scenario_summary(index, sequences),
        "sequence_report": sequences.report,
        "stat_scaler_fitted_on": {"split": TRAIN, "valid_graphs": int(((index["split"] == TRAIN) & index["valid"]).sum())},
        "consistency_features": consistency,
    }
    print(f"\n[{convention}] windows {section['windows']} valid {section['valid_windows']} "
          f"kept sequences {sequences.report['kept']} excluded {sequences.report['excluded_multiple_attack_types']}")
    for row in section["per_scenario"]:
        print(f"  {row['split']:<10} {row['scenario']:<7} windows {row['windows']:>6} valid {row['valid_windows']:>6} "
              f"gaps {row['time_gap_windows']:>4} sequences {row['kept_sequences']:>6} {row['kept_label_counts']}")
    return section, index, sequences


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--standardized-dir", required=True, help="Data Preparation standardized/ folder")
    ap.add_argument("--role2-root", required=True, help="Data Preparation folder containing windowing/ and paper_windowing/")
    ap.add_argument("--raw-json-root", default=None, help="optional: Data Preparation root with InTAS_highway_2*/ raw logs")
    ap.add_argument("--out", default=str(ROOT / "handoff"))
    ap.add_argument("--no-consistency", action="store_true", help="skip the additive per-sender consistency features")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    messages, approved = load_approved_messages(args.standardized_dir)
    messages = attach_attack_type(messages)
    print(f"Loaded {len(messages)} approved observations "
          f"(manifest std convention: {approved.std_convention}; checks: {messages.attrs['approved_checks']})")

    report = {
        "inputs": {
            "standardized_dir": str(Path(args.standardized_dir)),
            "manifest": approved.manifest_path,
            "scaler_sha256": approved.scaler_sha256,
            "features": list(approved.features),
            "approved_checks": messages.attrs["approved_checks"],
            "std_convention": approved.std_convention,
            "observations": [{"split": a, "scenario": b, "n": int(n)} for (a, b), n in
                             messages.groupby(["split", "scenario"]).size().items()],
            "circular_variant_used": False,
        },
        "node_key": {**key_overlap_report(messages, P0_NODE_KEYS),
                     "contract": P0_NODE_KEYS.name, "team_approved": P0_NODE_KEYS.confirmed},
        "transmission_identity": transmission_identity(messages),
        "namespace_evidence_normal": namespace_on_normal(args.standardized_dir, args.raw_json_root),
        "role2_totals": {c: role2_window_totals(args.role2_root, c) for c in CONVENTIONS},
        "conventions": {},
    }
    for convention in CONVENTIONS:
        section, _, _ = run_convention(messages, approved, args.role2_root, convention, out / convention,
                                       scaler_path=None if args.no_consistency else Path(args.standardized_dir) / "physical_scaler.npz")
        report["conventions"][convention] = section

    (out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    print(f"\nWrote {out / 'report.json'}")
    return report


if __name__ == "__main__":
    main()
