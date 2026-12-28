# Role 3 handoff: graphs, 34-D statistics and sequence index

Produced by `run_approved_pipeline.py` from Role 2's approved inputs (`standardized/`, manifest verified).
Scope: all four scenarios (Normal, CPO, CSO, Replay) in all three splits (Train, Validation, Test).

**Status: draft for the team.** Two window conventions are produced (`audit/` and `floored/`). The team has
not yet chosen one, and the node-key contract is not signed off (see the README, open items 1 and 2).
Until that decision, use the convention named in the README's current status, and treat the other as a
sensitivity run.

## Files (per convention folder `audit/` or `floored/`)

| File | Rows | Contents |
|---|---|---|
| `graph_index.csv` | one per window (50,400 audit, 50,076 floored) | Graph metadata, one row per graph |
| `graph_stats_raw_34.npz` | same order as `graph_index.csv` | `graph_id`, `stats` [G, 34] raw message-standardized statistics, `stat_names` |
| `stat_scaler.json` | — | Second-stage scaler: `mean` and `scale` (34 each), fitted on valid Train graphs |
| `sequence_index.csv.gz` | one per kept sequence (42,624 audit, 42,208 floored) | Sequence metadata, 10 graph ids each, label |
| `sequence_stats_34.npz` | same order as `sequence_index.csv.gz` | `sequence_id`, `stats` [K, 10, 34] second-stage scaled, `stat_names` |
| `sequences_excluded.csv` | header only here | Label-excluded sequences (none in this data) |

`../report.json` holds inputs, checks, per-scenario counts and the Role 2 cross-checks.
`../independent_check.json` is the result of `independent_check.py` (Mostafa's cross-check).

## Identifiers and joins

- **graph_id** is the window id, `split/run/convention/window_index`, for example
  `Train/InTAS_highway_2_dataReplay/highway_2_dataReplay/audit/3`. It is stable: a rerun on the same inputs
  gives the same ids, and the same statistics bit for bit (checked).
- **graph_index.csv** columns: `graph_id, window_id, convention, split, run, scenario, window_index,
  window_start_ns, window_end_ns, valid, exclusion_reason, label, label_id, attack_types, n_nodes,
  n_messages_raw, n_messages, n_self_messages_dropped, n_non_self_edges, n_imputed_values, role2_valid,
  role2_label`.
  - `window_start_ns` and `window_end_ns` are half-open: `[start, end)`, one second long.
  - `n_messages` is M, the retained rows used for the statistics and the label.
  - `n_non_self_edges` is E, the distinct directed sender to receiver pairs.
- **sequence_index.csv.gz** columns: `sequence_id, split, run, scenario, first_window_index,
  last_window_index, first_window_start_ns, window_ids, label, label_id, exclusion_reason`.
  - `window_ids` lists the 10 graph_ids in time order, separated by `;`. Each one is a row in
    `graph_index.csv`, and all ten are valid.
  - `sequence_id` is `seq|<first graph_id>`.
- The row order of `sequence_stats_34.npz` matches `sequence_index.csv.gz`. Check with `sequence_id`.

## Orders and encodings

- **34 statistics, in this order** (`stat_names` in each npz):
  `mean__<v>` (0–7), `std__<v>` (8–15), `min__<v>` (16–23), `max__<v>` (24–31), `log_message_count` (32),
  `graph_density` (33). The variables `<v>` are, in order: `position_x, position_y, speed_x, speed_y,
  acceleration_x, acceleration_y, heading, distance`.
- **Standardization.** The eight variables are standardized by Role 2's approved manifest (population std,
  ddof 0, fit on all Train receiver observations, 150,804 rows). The statistics are computed on those
  standardized values. They never use raw physical values.
- **Definitions** (checked against the authors' MATLAB, `code/1Experiments.m` lines 420–424):
  - Statistics run over the retained message rows of the window, not over nodes.
  - Std is the sample std (ddof 1). It is 0 when M = 1.
  - `log_message_count` = ln(1 + M).
  - `graph_density` = E / max(N(N−1), 1), where N is the number of nodes and self-loops do not count.
- **Second stage.** `sequence_stats_34.npz` is already second-stage scaled. To recover it from the raw
  statistics, use `(stats − mean) / scale` from `stat_scaler.json`. The scaler is fitted on valid Train graphs
  only, sample std, with a divisor of 1 when the std is below 1e-6.
- **Labels.** `label_id`: `normal` 0, `constant_position_offset` 1, `constant_speed_offset` 2, `data_replay` 3.
  These match Role 2's `class_id` and the authors' four-class encoding.
- **Node features.** The per-node features X, the adjacency A and `edge_index` are not stored here. They
  come from `graph_builder.build_graphs` and are deterministic. Role 6's GAT block needs them.

## Rules the outputs satisfy

- **Scenario and run isolation.** No window, graph or sequence mixes two scenarios or two runs. Each
  scenario has exactly one run in each split.
- **Continuity.** A sequence is 10 consecutive valid windows, stride 1. It is broken by an invalid window,
  a change of split, run or scenario, a missing window index, or a time step above 1.5 s. Sequences cannot
  cross these boundaries.
- **Labels.** A window takes the attack class of its retained messages. A sequence takes the attack class
  of its windows (one attack class gives that class, even with normal windows present). Two different
  attack classes exclude the unit with reason `multiple_attack_types`. None occur in this data, because each
  run carries one attack scenario.
- **Self-messages.** Messages with sender = receiver are dropped before anything else. This data has none.
- **Imputation.** Non-finite physical values are replaced by the Train mean, and counted. None occur here.

## Counts (audit / floored)

| Split | Scenario | Windows | Valid | Gaps | Sequences kept |
|---|---|---|---|---|---|
| Train | Normal, CPO, CSO, Replay | 5,831 / 5,783 each | all | 120 / 123 | 4,822 / 4,756 each |
| Validation | Normal, CPO, CSO, Replay | 1,581 / 1,575 each | all | 15 / 15 | 1,452 / 1,447 each |
| Test | Normal, CPO, CSO, Replay | 5,188 / 5,161 each | all | 99 / 101 | 4,382 / 4,349 each |

Sequence labels by scenario are in `../report.json` (`conventions.<c>.per_scenario`). For example, the
Replay Train audit sequences are 2,380 `data_replay` and 2,442 `normal`.

## How to load

```python
import numpy as np, pandas as pd, json
d = "handoff/audit"                                  # or "handoff/floored"
g = pd.read_csv(f"{d}/graph_index.csv")
gs = np.load(f"{d}/graph_stats_raw_34.npz", allow_pickle=True)
assert (gs["graph_id"] == g["graph_id"].to_numpy()).all()
s = pd.read_csv(f"{d}/sequence_index.csv.gz")
ss = np.load(f"{d}/sequence_stats_34.npz", allow_pickle=True)
assert (ss["sequence_id"] == s["sequence_id"].to_numpy()).all()
sc = json.load(open(f"{d}/stat_scaler.json"))
# stats of any graph
row = dict(zip(gs["graph_id"], gs["stats"]))[g["graph_id"][0]]
```

Use `split` to choose Train, Validation or Test. Fit nothing on Validation or Test.

## Cross-check (Mostafa)

`independent_check.py` recomputes, with code that does not import Role 3's builders:
the window index from `rcvTime` (checked against Role 2's own window tables, which differ only by a constant
per-run offset in paper mode); the 34 statistics for every window from the standardized columns; the second
stage scaler; and every stride-1 sequence by a sliding loop. Result for both conventions: PASS. The largest
statistic difference is 1.8e-14, and the sequence counts and identifiers match exactly.

## What is not settled

1. Window convention (audit or floored).
2. Node-key contract (sender and receiver IDs in one space). The attack-free check supports it, but the
   Replay check is not done.
3. Which timestamp the authors sorted by for "latest row" and for windowing (rcvTime is used here).
4. Scope: all four classes and three splits are generated. Confirm this is the agreed scope.
