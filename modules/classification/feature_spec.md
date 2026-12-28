# Classification feature specification, v2 (5 Dec 2026)

Updated after reading the authors' MATLAB code. Where v1 differs, v2 replaces it.

## Sources
- **[P]** Zhang et al., PLOS ONE 21(11) e0362960, read as extracts from https://pmc.ncbi.nlm.nih.gov/articles/PMC13773518
- **[C]** `code.zip`, https://zenodo.org/records/23688692: `1Experiments.m`, `2Experiments.m` (read, not run: no MATLAB here)
- **[R]** `code data.zip`, same record: result files
- **[D]** https://github.com/VeReMi-dataset/VeReMi-NextGen, commit acda994

Function names below exist in both scripts; the graph builder is identical in both.

## 1. Eight physical variables (names and order: CONFIRMED, [C] `cfg.featureNames`)

| # | Name | From the raw JSON [D] | Unit | Mapping status |
|---|---|---|---|---|
| 1 | position_x | `sender.pos` item 0 | m | inferred from name |
| 2 | position_y | `sender.pos` item 1 | m | inferred from name |
| 3 | speed_x | `sender.spd` × sin(`sender.hed`) | m/s | **our reconstruction** |
| 4 | speed_y | `sender.spd` × cos(`sender.hed`) | m/s | **our reconstruction** |
| 5 | acceleration_x | `sender.acl` × sin(`sender.hed`) | m/s² | **our reconstruction** |
| 6 | acceleration_y | `sender.acl` × cos(`sender.hed`) | m/s² | **our reconstruction** |
| 7 | heading | `sender.hed` | degrees | inferred from name |
| 8 | distance | Euclidean, `sender.pos` to `receiver.pos` (we use x, y) | m | concept confirmed (README in [C]); 2-D is ours |

**Gap:** [C] reads curated files `veremi_train.csv`, `veremi_validation.csv`, `veremi_test.csv` that already hold these columns. Neither archive contains those CSVs or the code that builds them. The sin/cos convention (heading clockwise from +y) matches vehicle displacement on the Validation export: median cosine 0.9986 over 5,122 pairs (`real_data_check.md`). How the authors built their CSVs is still unseen.

Do not use `*_noise` fields (simulated sensor error, per [D]).

## 2. Messages and graphs ([C] `readCuratedSplit`, `normalizeMessages`, `buildGraphsStandalone`)
- Drop self-messages (sender = receiver); sort by scenario, timestamp.
- Standardize the 8 variables with Train message mean and sample std; divisor 1 if std < eps. Heading is standardized linearly.
- Window per scenario: t0 = floor(min timestamp of that scenario in that split); bin = floor((t − t0) / 1 s).
- Nodes: union of sender and receiver IDs (keys only). Initialize all nodes with the window's mean message vector, then overwrite each sender with its rows in order, so the last row wins, including its distance.
- Adjacency: **A[receiver, sender] = 1**, plus self-loops. Keep if ≥ 2 nodes and ≥ 1 non-self edge.
- Graph label: the single attack class among its messages; two classes → excluded.

## 3. The 34 statistics (CONFIRMED, [C] `buildGraphsStandalone`)

| Index | Content |
|---|---|
| 0–7 | mean of each variable |
| 8–15 | std, sample (ddof 1); 0 if one row |
| 16–23 | min |
| 24–31 | max |
| 32 | ln(1 + M), M = message rows in the window |
| 33 | (non-self edges) / max(N(N−1), 1) |

Computed over **all message rows** (not node rows), on the **standardized** values.
Check: `tests/graph_stats_fixture.json`.

## 4. Window scaling, sequences, temporal descriptors ([C])
1. Per window build [64 GAT | 34 stats] = 98.
2. Standardize **all 98 columns** with mean and sample std over retained Train graphs; divisor 1 if std < 1e-6. So the stats are scaled a second time.
3. Sequences: 10 graphs, stride 1, per scenario, cut where the time step > 1.5 s. Label: single attack class present, else normal; two → excluded.
4. On the 34 scaled stat rows (`sequenceSummaryStandalone`): mean, std (ddof 1), min, max, last → 170, in that block order. `index = descriptor × 34 + channel`.
5. Classifier input: [128 BiLSTM | 170] = 298.

## 5. Classifier and metrics

| Setting | [P] | `1Experiments.m` | `2Experiments.m` | Our wrapper |
|---|---|---|---|---|
| Final trees | 800 | 150 (tuning 100) | 500 (tuning 200) | 800 |
| Leaf candidates | 1,3,5,10,20 (chose 1) | 1,2,3,6 | 20,30,40,50 | paper list, default 1 |
| Variables per split | validation-selected | ceil(√p) | ceil(√p) | 18 |
| Prior | uniform | uniform | uniform | balanced weights |
| Selection | validation | accuracy | accuracy | accuracy |
| Final fit | not seen in extracts | Train + Validation | Train + Validation | **Train only** (team rule) |
| GAT epochs, rate | 25, 0.005 | 8, 0.001 | 3, 0.001 | Neural Models |
| Noise-augmented training | not seen in extracts | none | yes, for the proposed model | none |

**Neither released script matches the paper's 800 trees.** Team decision needed on which to follow.

Macro-F1: [P] text describes it from macro precision and recall. [C] and [R] use the mean of per-class F1: recomputing the six confusion matrices in `ablation_details.json` with `metrics.py` matched the stored value (0.965079 for the full model; the other formula gives 0.966123). Report `macro_f1_per_class` when comparing with their files.

## 6. Still open
| Question | How to close |
|---|---|
| Exact CSV construction: speed/acceleration components, timestamp unit, class/scenario fields | ask authors |
| Which settings produced the paper's tables | ask authors |
| Code behind `ablation_details.json` and `seed_*.mat` (`paperExperiments` is named in their README but absent) | ask authors |
| `seed_*.mat` contents | not decoded here (MATLAB v7.3 tables) |
| scikit-learn vs MATLAB `fitcensemble` differences | accept and document |
