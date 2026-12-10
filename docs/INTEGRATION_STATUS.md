# Integration Status — 10 Dec 2026

## Included
- Role 2: loader/windowing implementation, validation notes, tests.
- Role 3: graph builder, graph statistics, label resolution, sequence builder, fixtures/tests.
- Role 4: physical features, temporal features, preprocessing, Bagged Trees, metrics, leakage guard, tests, feature specification and handoff.
- Role 5: attribution pilot scripts and compact output artifacts. Raw JSON data is excluded.
- Role 6: GAT and BiLSTM proof-of-concept, shape tests, training notes.
- Project Lead scaffold and repository documentation.

## Test status (rechecked after package-import fixes)
- Role 2 + Role 3 unit suite: `118 passed, 1 skipped`.
- Role 4 unit suite: `48 passed`.
- Role 6 prototype shape suite: `10 passed`.
- Package import smoke test: all 10 core Role 2/3 feature and graph modules imported successfully through `v2x_misbehavior.*` package paths.
- Role 5: no automated test suite supplied. Data-dependent scripts require local dataset files and have not been run as part of this integration.
- Role 5 Python source syntax compilation: checked; this does not validate data-dependent runtime behavior.

## Known integration boundaries (not silently patched)
1. Role 2/3 package import paths have been smoke-tested; legacy standalone import compatibility is retained for the supplied tests. Role 4 remains in its standalone module folder and has not yet been folded into the same production package API.
2. The Role 4 physical feature extraction contains documented reconstruction choices for raw JSON conversion; see `modules/role4/feature_spec.md`.
3. Role 5 scripts expect a local `data/` directory and currently use standalone relative paths. Dataset is deliberately not included.
4. Role 6 is a proof-of-concept for tensor shapes and gradients, not trained model weights or an end-to-end classifier.
5. The complete data-to-model pipeline has not yet been executed on the full dataset. No full training run or model-performance claim is made.

## Data and interpretation safeguards
- Role 5's local/centralized coverage metrics describe evidence availability, not source-attribution accuracy.
- Paper-confirmed details, released-code details, and team reconstruction assumptions are distinguished in Role 4's `feature_spec.md` and Role 6's `training_notes.md`.
- Do not report prototype test passes as model accuracy or paper reproduction.
