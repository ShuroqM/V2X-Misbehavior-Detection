# Classification (Mostafa): physical branch, baselines, final fusion

Week 1 code is kept as it was. This round adds ID alignment, the physical-only and fused
models, and one coordinated final Test run. No real data was available while writing this,
so everything below is tested on synthetic files only (`synthetic_data.py`).

## Run
    python -m pytest -q                                   # 66 tests
    python develop.py run_config.json --out frozen_config.json
    python final_test.py run_config.json frozen_config.json --out final_test_out

`run_config.json` lists the Train/Validation/Test files, seed, class scope and tree settings
(see `synthetic_data.make_all` for an example). `develop.py` never opens Test files.

## What the final run enforces
- The descriptor contract (`descriptor_contract.json`) must be approved by the Team Leader. It is "proposed" now, so the final run refuses.
- `frozen_config.json` must be unedited, and Train/Validation input files must match their checksums from the freeze.
- Mariam's Test embeddings must match her handoff manifest (sha256, sequence count) and her sequence IDs must equal Moaz's canonical ones exactly: no missing, extra, duplicate or reordered IDs. Nothing is reordered for her.
- Train, Validation and Test share no sequence ID and no graph ID.
- `final_test.lock` is written before any model sees Test, so the run happens once. IDs are checked before the lock, so a bad handoff does not use it up.
- Both models (physical-only 170-D, fused 298-D) are fitted on Train only and scored on Test in that same run. The report gives accuracy, per-class precision/recall/F1, macro-F1 (both formulas), confusion matrices, class scope, split, seed and unit (one ten-window sequence). Paper numbers are not mixed in.

## Files
| File | Purpose |
|---|---|
| feature_names.py, physical_features.py, temporal_features.py | unchanged from Week 1 |
| preprocessing.py, metrics.py, leakage_guard.py | unchanged |
| bagged_trees.py | now also builds the 170-D physical-only model (`expected_names`) |
| alignment.py, alignment_report.py | strict ID checks; the verification report (`python alignment_report.py run_config.json`) |
| physical_branch.py | loaders for Moaz's index/statistics and Mariam's embeddings, 34 x 10 to 170 |
| pipeline.py, develop.py, final_test.py | split loading, Validation selection and freeze, single Test run |
| descriptor_proposal.md, descriptor_contract.json | the five descriptors, waiting for the Team Leader |
| handoff_to_mariam.md | what her embeddings export must look like |
| synthetic_data.py | fake handoff files for tests and dry runs |
| real_data_check_v2.md | check of Data Preparation Validation exports incl. paper window mode |
| feature_spec.md, handoff_role3.md, real_data_check.md | Week 1 notes |

## Assumptions to confirm with teammates
- Moaz: checked against his real output format (`sequences_kept.csv` + `sequence_stats_34.npz`, from his `example.py`). Config uses `sequences` / `sequence_stats` / `embeddings` paths and `stats_scaling: "as_delivered_by_role3"`. His statistics already carry the second scaling, so I do not scale again (the code refuses `train_fit` with his files). The older `index`/`stats` layout is still supported.
- Mariam: embeddings as NPZ (`sequence_ids`, `embeddings`) plus a manifest with `sha256` and `n_sequences`.
- Team Leader: see the four decisions at the end of `descriptor_proposal.md` (descriptors, second scaling of the 34 statistics, tree settings, Train-only final fit).

## Not done
- Nothing has been run on real data. Real-data results, and the check of Moaz's 34 statistics against `tests/graph_stats_fixture.json`, wait for his files.
- scikit-learn trees are not guaranteed to match MATLAB `fitcensemble`. Documented, accepted.
