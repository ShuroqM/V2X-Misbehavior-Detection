# Neural Models (Mariam): GAT, 98-D window inputs, BiLSTM  -  real-data stage

Replication of Zhang et al. (2026). Follows the authors' released MATLAB (`1Experiments.m`, `gatEmbed.m`) wherever it
specifies something; every choice that comes from code and not from the paper text is marked "code" in
`training_notes.md`.

## Inputs (not in this folder)
- Graph Construction's canonical handoff folder `../graph_sequence/handoff/floored/` (graph_index.csv, sequence_index.csv.gz, sequence_stats_34.npz,
  stat_scaler.json). Place Moaz's `../graph_sequence` folder next to these scripts.
- `graphs/graphs_floored.npz` (included): every graph's node features and edges, exported from Data Preparation's approved standardized
  data by Graph Construction's own code. To regenerate: `python export_graphs.py --standardized-dir <role2>/standardized --role2-root <role2>`.
  It matches Moaz's handoff exactly (same 50,400 graph ids and order, statistics difference 0.0, same labels).

## Run (in order)
    pip install -r requirements.txt
    python -m pytest -q tests                                                            # 19 tests
    python train_gat.py --graphs graphs/graphs_floored.npz --preset code --seed 2022 --out runs/gat_code_2022
    python train_bilstm.py --graphs graphs/graphs_floored.npz --gat-dir runs/gat_code_2022 \
           --role3-dir ../graph_sequence/handoff/floored --seed 2022 --out runs/bilstm_code_2022
    # only after GAT, BiLSTM and scalers are frozen (once; writes a lock file):
    python export_test.py --graphs graphs/graphs_floored.npz --gat-dir runs/gat_code_2022 \
           --role3-dir ../graph_sequence/handoff/floored --bilstm-dir runs/bilstm_code_2022 --i-confirm-frozen

## What each stage writes
- `gat_log.json`: settings, seed, environment, per-epoch losses. `gat_embeddings.npz`: 64-D per graph, RAW, ids in Graph Construction's order.
- `gat_embedding_scaler.json`: Train-only mean/std for the 64 columns (ddof 1, as MATLAB `std`).
- `embeddings_train.npz`, `embeddings_validation.npz` (+ `.manifest.json` with sha256): `sequence_ids` + `embeddings [n,128]`,
  in Graph Construction's sequence order. This is the format Mostafa's code reads.
- `bilstm_log.json`: settings, seed, environment, validation trajectory.

## Checks enforced in code
No missing, duplicate, extra or reordered graph ids; sequence ids identical to Graph Construction's index; every sequence has 10 known
windows; Graph Construction's scaled statistics are recomputed from raw statistics and its scaler (difference must be <= 1e-5; observed 0.0);
embedding scaler is fitted on Train graphs only and applied unchanged; Test embeddings are never produced by training.


## Update (Dec 26): BiLSTM with consistency inputs (optional)
`train_bilstm.py --consistency-dir ../graph_sequence/handoff/floored` appends Graph Construction's 29 per-sender consistency features to each window
(98 -> 127 inputs; signed log1p, then Train z-score). Without the flag nothing changes (98-D, as before).
Result (Validation only): temporary-head accuracy 51% -> 77%, but the fused trees do not improve (87.3% without the embedding,
86.5% with it). Details and the pre-registered rule: `training_notes.md`. Test embeddings are still exported only after the team
freezes (`export_test.py`; it needs the same `--consistency-dir` handling before use - not wired yet).
