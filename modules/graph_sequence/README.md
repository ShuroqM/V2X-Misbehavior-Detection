# Graph Construction: graphs, sequences and the 34 graph statistics

## Status

| Item | State |
|---|---|
| Inputs | Data Preparation's approved standardized observations and manifest, all four scenarios and three splits. Hashes and standardization verified on every load. |
| Canonical 34-D statistics | `graph_statistics.py`. Verified against the authors' MATLAB definitions (table below) and against an independent recomputation. |
| Graphs and sequences | Canonical production output uses `floored` only. `audit` is retained for historical comparison and tests. |
| Independent cross-check (Mostafa) | `independent_check.py`: historical checks cover both conventions; production uses `floored`. |
| Tests | 128 pass, 1 skipped (`python -m pytest -q`; set `V2X_ROLE2_ROOT` to include the real-data regression). |
| Handoff to Mariam | `handoff/README.md`. Canonical files are in `handoff/floored/`. |
| Team decisions still open | Window convention: CONFIRMED `floored`. Node-key convention: CONFIRMED as one shared key space for `sender_id` and receiver filename ID. |

## What changed in this round

- **Approved inputs replace Graph Construction's own scaler.** `approved_input.py` reads Data Preparation's `standardized/` folder,
  checks the manifest and file hashes, and recomputes the standardized values from the `_raw` columns
  (maximum difference 0.0). The raw columns are dropped before any statistic is computed.
- **The Week 1 scaler is retired.** It was fitted on the Replay scenario's Train rows only, with sample std.
  The manifest is fitted on all four scenarios' Train observations (150,804 rows), with population std.
- **Four scenarios, three splits.** Earlier outputs covered only Replay. All four are now built.
- **Scenario isolation.** The graph index carries `scenario`, and sequences break at a scenario change as
  well as at a split or run change.
- **Stable ids.** `graph_id` is the Data Preparation window id, `split/run/convention/window_index`. The sequence id is
  `seq|<first graph_id>`. The previous sequence id format is gone.
- **Replay topology unchanged.** Week 1's Replay windows, validity, labels and counts were compared with the
  new run and match on all 12,600 audit and 12,519 floored windows. Only the statistics change.
- **Old outputs archived.** `archive/week1_replay_subset_own_scaler/` holds the superseded Week 1 outputs.

## Inputs and their verification

Data Preparation provides `standardized/manifest.json`, `physical_scaler.npz` and the three
`*_standardized.parquet` files. Loading checks:

1. sha256 of each parquet and of the scaler equals the manifest;
2. the scaler parameters in the npz equal the manifest;
3. stored standardized values equal `(raw − mean) / scale` from the `_raw` columns, within 1e-9 (observed 0.0);
4. Train standardized columns have mean 0 and population std 1 (observed deviations about 2e-13);
5. scenario, run and class agree (Normal rows have class 0 and attacker 0; attack rows carry the class of
   their scenario; one run per scenario and split);
6. no receiver or sender id, receive time or send time is missing; no message is received before it is sent.

The circular-heading variant (`standardized_circular/`, nine features) is not used. The canonical statistics
are defined over the eight-feature manifest.

Data Preparation's raw receiver logs are present only for the Normal scenario, and only for a subset
(3,294 Train, 8,131 Validation and 9,252 Test messages). Where they are present, the re-derived physical values
match the parquet exactly (maximum difference 7e-15). This confirms the speed and acceleration convention
(`speed_x = speed·sin(heading)`, `speed_y = speed·cos(heading)`, the SUMO convention used by Data Preparation's
`four_class_loader.py`).

## Results

Observations: 37,701 (Train), 17,977 (Validation) and 44,259 (Test) per scenario, 399,748 in total.
No self-messages, no non-finite values, no invalid windows, no multi-attack units.

| Convention | Windows | Sequences kept | Excluded | Data Preparation agreement |
|---|---|---|---|---|
| audit | 50,400 | 42,624 | 0 | valid flags and labels agree on all windows |
| floored | 50,076 | 42,208 | 0 | valid flags and labels agree on all windows |

Per-scenario and per-split counts are in `handoff/README.md` and `handoff/report.json`.

## Canonical 34-D statistics: verification against the source

Definitions are taken from the authors' MATLAB (`code/1Experiments.m`). The Python implementation is
`graph_statistics.compute_graph_statistics`.

| Item | Authors' code | Graph Construction | Result |
|---|---|---|---|
| Aggregation level | `rawFeatures = P{:,cfg.featureNames}` (line 420), one row per message in the window | `Z` = retained message rows of the window | agrees |
| Mean, min, max | `mean`, `min`, `max` over `rawFeatures` (lines 421–423) | the same, over message rows | agrees |
| Std convention | `std(rawFeatures,0,1,'omitnan')` (line 422): weight 0, so sample std (ddof 1) | `Z.std(ddof=1)`, 0 when M = 1 | agrees |
| Log message count | `log1p(height(P))` (line 424), with self-messages already removed | `ln(1 + M)` | agrees |
| Density | `(nnz(A)−n)/max(n*(n−1),1)` (line 424), with `A = A | eye(n)` (line 404), so self-loops do not count | `E / max(N(N−1),1)` | agrees |
| Adjacency | `A(receiver,sender) = true` (line 402) | `A[receiver, sender] = 1` | agrees |
| Input values | `normalizeMessages` standardizes before graphs are built (lines 30, 350–356) | Data Preparation approved standardized columns | agrees in form; the scaler differs, see item 1 below |
| Second stage | `embeddingMean`, `embeddingStd = std(·,0,2)` over training graphs (lines 47–48) | `StatScaler`: sample std, floor 1e-6, Train valid graphs only | agrees (floor differs, see item 3) |
| Window origin | `t0 = floor(min(S.timestamp))` per scenario (line 373) | `floored` convention | agrees, if `timestamp` is `rcvTime` (item 2) |
| Sequence break | `diff(times) > 1.5*windowSeconds` (line 458) | step above 1.5 s, or index jump | agrees |

Unresolved items from this comparison:

1. **Standardization convention.** The approved manifest uses population std (ddof 0). The authors' script uses
   sample std (ddof 1, line 26). The two differ by a factor of sqrt(N/(N−1)) with N = 150,804, about 3e-6
   relative. Graph Construction follows the approved manifest. This is flagged for the team, not changed.
2. **Timestamp.** The curated CSV the authors used is not in the archive, so the column behind `timestamp` (lines
   346, 373, 374) is unknown. Graph Construction windows on `rcvTime`, and Data Preparation's windows use `rcvTime` too.
3. **Zero-variance floor.** The MATLAB code uses `eps` (about 2.2e-16) for the message scaler (line 27). The
   manifest uses 1e-12. Graph Construction's second stage uses 1e-6. None of these is reached on this data, and the team
   should pick one.
4. **Graph label.** The authors label a node by the largest class id it sends (`yNode`). Graph Construction labels a window
   from the attack classes of its retained messages. These agree whenever one attack class is present, which
   holds here by construction (one attack scenario per run). The rules differ only in mixed windows, which do
   not occur.

Graph Construction's implementation and the independent check agree on all 50,400 + 50,076 windows to 1.8e-14.

## Node-key evidence and approved contract

The approved contract maps sender and receiver ids into one shared key space (`contracts.P0_NODE_KEYS`).
Facts from this run:

- Every receiver id appears as a sender id in every split (100%), and no message is a self-message. The
  authors' code also treats both columns as one vehicle set (`vehicles = unique([P.sender_id;P.receiver_id])`,
  line 380).
- Attack-free check (Normal scenario, raw receiver logs supplied): 180 ids with their own log and broadcasts
  were compared, 42 in Train, 59 in Validation and 79 in Test. Every one has a median gap between its own
  logged position and its broadcast position below 1 m (overall median about 0.1 m).
- This covers 180 of 841 distinct ids, and only receivers whose raw logs are in the archive. The earlier
  Replay analysis (71% of 810 ids within 1 m) cannot be re-run, because the Replay raw logs are not in the
  archive.
- Replay messages differ from Normal messages in receive times for about 9% of rows, and in sender position
  for attacker rows (median about 209 m). CPO attacker rows differ by a median of about 66 m. CSO attacker
  rows show no position change, which fits a speed-based attack. These comparisons match rows by receiver
  and row index.

What would settle it: the Replay raw receiver logs, run through `namespace_on_normal`, with the same
comparison restricted to attacker-free broadcasts.

## Files

| File | Role |
|---|---|
| `approved_input.py` | **New.** Loads Data Preparation's approved inputs, verifies them, drops raw columns, checks observation rules. |
| `run_approved_pipeline.py` | **New.** Production runner: four scenarios, both conventions, Data Preparation cross-checks, handoff outputs. |
| `independent_check.py` | **New.** Mostafa's cross-check. Shares no builder code. |
| `handoff/` | Outputs for Mariam, with `handoff/README.md`, `report.json` and `independent_check.json`. |
| `contracts.py` | Constants, the eight variable names, class ids, and the node-key contract (working, not signed off). |
| `graph_builder.py` | Windows to graphs. Accepts the approved standardized rows (production) or the legacy `MessageScaler`. Carries scenario and convention. |
| `graph_statistics.py` | The canonical 34 statistics (`STAT_NAMES`) and the second-stage `StatScaler`. |
| `labels.py` | One label rule for windows and sequences. |
| `sequence_builder.py` | Stride-1 sequences of 10 valid graphs, with scenario isolation, independent count and reconciliation. |
| `run_real_subset.py` | **Legacy (Week 1).** Fits its own scaler on the Replay raw subset. Superseded by `run_approved_pipeline.py`. Kept for reference. |
| `synthetic.py`, `example.py` | Synthetic data for tests and the example (not VeReMi). `example_output/` is regenerated. |
| `vendor_data_preparation/`, `vendor_classification/` | Data Preparation `windowing.py` and `loader.py`, and Classification files, unchanged (md5 checked in `VENDORED_SOURCES.md`). |
| `archive/` | Superseded Week 1 outputs. |
| `tests/` | Unit and fixture tests; `test_approved_input.py` (new); `test_real_approved.py` (real-data counts); `test_real_subset.py` (legacy). |

## Run

```
pip install -r requirements.txt
python -m pytest -q
python run_approved_pipeline.py --standardized-dir <role2>/standardized --role2-root <role2> \
       --raw-json-root <role2> --out handoff          # raw logs optional: node-key diagnostic only
python independent_check.py --standardized-dir <role2>/standardized --role2-root <role2> --handoff handoff
V2X_ROLE2_ROOT=<role2> python -m pytest -q tests/test_real_approved.py
python example.py                                      # synthetic only
```

The pipeline takes about 2.5 minutes. Two runs on the same inputs give bitwise identical statistics and
identical ids. The independent check takes about one minute.

## Pipeline

1. **Input.** Approved observations and their standardized values (verified). Raw physical columns are dropped.
2. **Attack type.** From the validated scenario (Normal, CPO, CSO or Replay).
3. **Windows.** Data Preparation windowing (vendored, unchanged), per convention. Ids are `split/run/convention/index`.
   Cross-checked against Data Preparation's audit and paper tables.
4. **Self-messages** (sender key = receiver key) are dropped first. Counted, then ignored.
5. **Nodes and edges.** Sorted distinct keys of senders and receivers. `A[receiver, sender] = 1`, with self-loops.
6. **Node features** (for the GAT block, not in the handoff). Window mean of the retained standardized rows; each
   sender then takes its latest retained row by `rcvTime`, ties broken by `receiver_file` and `source_row`.
7. **34 statistics** over the retained standardized rows, then the second-stage `StatScaler` (valid Train graphs).
8. **Sequences.** Stride 1 over valid windows. A sequence never crosses an invalid window, a split, run or
   scenario change, a step above 1.5 s, or an index jump.
9. **Labels.** Window label from its retained messages; sequence label from its 10 windows. Two attack classes
   exclude the unit (`multiple_attack_types`).
10. **Independent count.** `expected_sequence_count` (cumulative sums, no enumeration) must match the enumerated
    count before label exclusion, and the difference must equal the excluded count.

## Contracts for other roles

See `handoff/README.md` for the schemas, the joins and the encodings. In short: `graph_index.csv` (one row per
window), `graph_stats_raw_34.npz` (34 raw statistics), `stat_scaler.json` (second stage),
`sequence_index.csv.gz` (ten graph ids and a label per sequence), and `sequence_stats_34.npz`
([K, 10, 34], second-stage scaled). Neural Models's `assemble_inputs` takes the sequence tensor and the GAT block.

## Decisions

| # | Decision | Basis | Change in |
|---|---|---|---|
| 1 | Self-messages dropped before everything else | Classification handoff, build rule 1 | `graph_builder._build_one` |
| 2 | Node key: sender_id and receiver filename id in one space (team-approved contract) | Open item 2; the authors' code uses one vehicle set | `contracts.P0_NODE_KEYS` |
| 3 | Latest sender row = largest `rcvTime`, ties by `receiver_file`, `source_row` | Classification says "time order" without naming the timestamp | `contracts.ORDER_COLUMN` |
| 4 | **Superseded.** Standardization is Data Preparation's approved manifest (population std, all Train observations). | Team's approved manifest | `approved_input.load_approved_messages` |
| 5 | Non-finite physical value replaced by the Train mean (standardized 0), counted; window stays valid. None occur. | Classification preprocessing docstring | `ApprovedStandardization.standardized_rows`, `MessageScaler.transform` |
| 6 | Statistics over message rows, not nodes; M = retained rows | Authors' `rawFeatures` (line 420) | `graph_statistics.compute_graph_statistics` |
| 7 | Adjacency `A[receiver, sender]`; `edge_index = [sender; receiver]`; self-loops in both | Classification handoff, rule 3; authors line 402 | `graph_builder._build_one` |
| 8 | Validity recomputed, not copied from Data Preparation. Invalid when no retained message, fewer than two nodes or no edge, or two attack classes. | Data Preparation's flag counts self-messages | `graph_builder._build_one` |
| 9 | **Updated.** Attack class from the validated scenario (Normal, CPO, CSO, Replay). | Data Preparation `class_id` | `run_approved_pipeline.attach_attack_type` |
| 10 | Second-stage scaler fitted on valid Train graphs, 34 columns, sample std, floor 1e-6 | Classification handoff, rule 5; authors lines 47–48 | `graph_statistics.fit_stat_scaler` |
| 11 | Sequence breaks: invalid window, split/run/scenario change, step > 1.5 s (exactly 1.5 s is kept), index jump | Classification handoff, rule 6; authors line 458 | `sequence_builder._pair_reasons` |
| 12 | **Updated.** Isolation unit = (split, run, scenario). Each scenario has one run per split, so the two coincide. | Data Preparation groups by (split, run) | `sequence_builder` |
| 13 | Sequence label: one rule for windows and sequences; two attack classes exclude | Brief steps 9 and 10 | `labels.resolve_label` |
| 14 | **New.** Both window conventions produced; neither chosen. | Open item 1 | `run_approved_pipeline.CONVENTIONS` |

## Verification

- **Inputs.** Hashes, recomputation and rules (see Inputs). Tampered parquet, wrong scaler and corrupted
  standardized values are each rejected in tests.
- **Windows.** Window index equals Data Preparation's audit index on every observation (offset 0). Paper-mode offsets are
  constant within each run (1 for Train and Test, 0 for Validation). Validity and labels agree on every window.
- **Statistics.** Recomputed for every window with separate code (`independent_check.py`), maximum difference
  1.8e-14.
- **Sequences.** Recounted by a sliding loop; identifiers and counts match exactly; sequence tensors agree.
- **Determinism.** Two runs give bitwise identical statistics, scaler parameters and sequence tensors.
- **Isolation.** Test: consecutive Normal and Replay windows inside one run do not form a sequence.
- **Leakage.** Second-stage scaler fitted on Train graphs only. The approved scaler is Train-only by construction.

## Remaining source-verification notes

1. **Window convention — RESOLVED.** The team selected `floored` for all canonical production outputs. Audit is retained only as a legacy diagnostic and must not feed the final model.
2. **Node-key convention — RESOLVED BY TEAM DECISION.** Sender IDs and receiver filename IDs use one shared key space. The available coverage diagnostics remain documented as limitations, not as an open approval item.
3. **Latest-row timestamp (decision 3).** `rcvTime` is used. `sendTime` is the alternative.
4. **Standardization convention.** Population std in the approved manifest, sample std in the authors' code.
   Effect about 3e-6 relative. Follow the manifest unless the team says otherwise.
5. **Zero-variance floor.** 1e-12 (manifest), `eps` (authors' message scaler) and 1e-6 (second stage). None is reached here.
6. **Scope.** All four classes and three splits are generated. Confirm this is the agreed scope.
7. **GAT block.** Neural Models's 64 columns are not produced here; `assemble_inputs` waits for them.

## Questions

For Data Preparation:
- Is `standardized/` the approved set? Is `standardized_circular/` retired?
- The raw receiver logs in the archive cover only part of the Normal scenario. Is the full raw set available for the Replay check?
- Which timestamp did the authors use for `timestamp` in the curated CSV?

For the Team Leader:
- Which window convention is approved?
- Is the node-key contract (one key space for sender and receiver ids) approved?
- Is the scope (four classes, three splits) approved?

For Classification:
- Which timestamp did the authors sort by for "latest row"?
- Which zero-variance floor did the authors' message scaler use?


## Update v2.6: per-sender consistency features (additive)

Why: with only the 34 graph statistics, trees reach ~60% Validation accuracy. Constant-speed-offset and data-replay attacks only
show when one sender is followed over time. `consistency_features.py` adds those checks. **Nothing existing changed**: the
34-stat files, sequence index and scaler are byte-for-byte identical to v2.5 (verified).

New outputs per convention (`handoff/audit/`, `handoff/floored/`):
* `sequence_consistency_87.npz` - `features` (n_sequences x 87), `sequence_id` (same order as `sequence_stats_34.npz`), `feature_names`.
* `window_consistency_29.csv.gz` - the 29 window-level features by `window_id`.

Features per window: for 5 residuals (reported-vs-implied velocity, acceleration residual, position jump, speed change, heading change)
the message mean / max / p90 and the per-sender max / median, the share of comparable messages, and a distance-vs-position check
(mean / max / share above 1 m). Per sequence: mean, max and last over the 10 windows (87 columns). They are unscaled; if a model needs
scaling, fit it on Train only. Sender following uses `sender_alias`; `sender_id` is never a feature.

Run: the default command also writes them; `--no-consistency` skips them. Check the effect (Train -> Validation only, Test never used):

    python check_consistency_gain.py --handoff handoff/audit
    # 170 physical: 60.4% -> 170 + 87 consistency: 87.3% Validation (log: handoff/consistency_gain_check.log)

Open point for the final run: the distance check needs the receiver's own position. v2.6 uses the receiver's own broadcasts in the
attack-free Normal run of the same split (attacks are added onto that baseline). Swap in the receiver positions from the raw logs
(`receiver.pos`) when they are available for all splits; pass them as `receiver_positions` to `build_consistency`.
Absolute-position statistics are not needed for the gain (86.9% without them), which matters because Test is a different area.
