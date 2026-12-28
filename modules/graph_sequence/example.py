"""End-to-end Graph Construction run on SYNTHETIC data (not VeReMi).

    python example.py

Writes graph_index.csv, sequences_kept.csv, sequences_excluded.csv, sequence_stats_34.npz and
report.json to example_output/. The synthetic generator, not the real subset, produces the input.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
for p in (ROOT, ROOT / "vendor_data_preparation", ROOT / "vendor_classification"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from graph_builder import (  # noqa: E402
    build_graphs,
    fit_message_scaler,
    graph_index_table,
    graph_stats_matrix,
    key_overlap_report,
    role2_agreement,
)
from graph_statistics import STAT_NAMES, fit_stat_scaler  # noqa: E402
from sequence_builder import build_sequences  # noqa: E402
from synthetic import simulate_dataset, windowed  # noqa: E402


def main(out_dir=ROOT / "example_output"):
    observations, windows = windowed(simulate_dataset(seed=0))
    print(f"Observations: {len(observations)}   windows: {len(windows)}   (synthetic, Data Preparation audit windowing)")

    print("\nNode-key diagnostics (approved contract):")
    for key, value in key_overlap_report(observations).items():
        print(f"  {key}: {value}")

    scaler = fit_message_scaler(observations)
    graphs = build_graphs(observations, windows, scaler)
    index = graph_index_table(graphs)
    raw_stats = graph_stats_matrix(graphs)

    stat_scaler = fit_stat_scaler(index, raw_stats)
    scaled = stat_scaler.transform(raw_stats)
    sequences = build_sequences(index, scaled)
    report = sequences.report

    print("\nPer split:")
    for split, part in index.groupby("split"):
        valid = int(part["valid"].sum())
        excluded = part.loc[~part["valid"], "exclusion_reason"].value_counts().to_dict()
        kept = int((sequences.table["split"] == split).sum())
        print(f"  {split:<10} windows {len(part):>4}  valid {valid:>4}  excluded {excluded}  sequences kept {kept}")

    print("\nAgreement with Data Preparation flags (differences are expected only on self-message attacks):")
    for key, value in role2_agreement(index).items():
        print(f"  {key}: {value}")

    print("\nSequence reconciliation:")
    for key in (
        "segments", "expected_independent", "enumerated", "kept",
        "excluded_multiple_attack_types", "difference_expected_minus_kept",
        "boundary_reasons", "kept_label_counts",
    ):
        print(f"  {key}: {report[key]}")

    example = next(g for g in graphs if g.valid)
    print("\nExample valid graph:", example.window_id)
    print(f"  nodes N={example.n_nodes}  messages M={example.n_messages} (raw {example.n_messages_raw}, "
          f"self dropped {example.n_self_messages_dropped})  non-self edges E={example.n_non_self_edges}")
    print(f"  X {example.X.shape}  A {example.A.shape}  edge_index {example.edge_index.shape}  label {example.label}")
    print(f"  node map (bookkeeping only): {example.node_map}")
    print(f"  stats: {len(STAT_NAMES)} values, first {STAT_NAMES[0]}={example.stats[0]:.4f}, "
          f"last {STAT_NAMES[-1]}={example.stats[-1]:.4f}")

    if sequences.table.empty:
        raise SystemExit("no sequences produced; check the synthetic run")
    first = sequences.table.iloc[0]
    print(f"\nFirst sequence {first['sequence_id']}: label {first['label']}, "
          f"window_ids {list(first['window_ids'])[:2]} ... {list(first['window_ids'])[-1]}")
    print(f"Sequence statistics tensor: {sequences.stats.shape} = [K, 10, 34]")

    out_dir.mkdir(parents=True, exist_ok=True)
    index.to_csv(out_dir / "graph_index.csv", index=False)
    sequences.table.to_csv(out_dir / "sequences_kept.csv", index=False)
    sequences.excluded.to_csv(out_dir / "sequences_excluded.csv", index=False)
    np.savez_compressed(out_dir / "sequence_stats_34.npz", stats=sequences.stats)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=str))
    print(f"\nWrote outputs to {out_dir}")


if __name__ == "__main__":
    main()
