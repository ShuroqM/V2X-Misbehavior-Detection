# Role 4: physical features and classical baseline (Week 1)

## Run (from this folder)
    python -m pytest -q          # requires versions in requirements.txt
    python demo_synthetic.py     # 800-tree shape check on random data
Tested with Python 3.13.18. No real data is used and no input paths are needed.

## Files
- feature_spec.md, handoff_role3.md: specification and Day 2–3 message
- feature_names.py: single source of feature order
- physical_features.py: raw message → 8 variables (speed/acceleration split is our reconstruction)
- real_data_check.md: checks on Role 2's Validation export
- preprocessing.py: the two train-fitted standardizations
- temporal_features.py: [10,34] → 170
- bagged_trees.py: 298 features, 800 trees, Train-only fit, validation selection
- metrics.py, leakage_guard.py
- tests/

## Use
    from temporal_features import temporal_features_batch
    from bagged_trees import BaggedTrees, fuse_features
    from feature_names import MODEL_FEATURE_NAMES as names
    X = fuse_features(bilstm_128, temporal_features_batch(stats_n_10_34))
    model = BaggedTrees().fit(X, y, names, split="train")
`split="train"` is a declaration by the caller; the code cannot verify where rows came from.
The leakage guard checks column names, not values.
Class ids: 0 normal, 1 position offset, 2 speed offset, 3 data replay. For Week 1 data use labels=(0, 3).

## Checklist
| Task | State |
|---|---|
| Send handoff_role3.md, feature_names.py, physical_features.py and the fixture | ready |
| Verify heading convention on real data | done on Validation export |
| temporal_features.py, bagged_trees.py, metrics, guard, tests | done on synthetic data |
| Team decision: tree settings, Train+Validation refit | open |
| Verify Role 3's 34 statistics; demo; teammate review | open |
