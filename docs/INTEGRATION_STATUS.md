# Integration Status — 10 Dec 2026

## Included
- Role 2: loader/windowing implementation, validation notes, tests.
- Role 3: graph builder, graph statistics, label resolution, sequence builder, fixtures/tests.
- Role 4: physical features, temporal features, preprocessing, Bagged Trees, metrics, leakage guard, tests, feature specification and handoff.
- Role 5: attribution pilot scripts and compact output artifacts. Raw JSON data is excluded.
- Role 6: GAT and BiLSTM proof-of-concept, shape tests, training notes.
- Project Lead scaffold and repository documentation.

## Test status
- Role 2 + Role 3: `118 passed, 1 skipped` (executed during package assembly).
- Role 4: not yet executed in this assembly environment; run from `modules/role4` after installing `requirements-role4.txt`.
- Role 6: not yet executed in this assembly environment; run from `modules/role6` after installing `requirements-role6.txt`.
- Role 5: no automated test suite supplied. Data-dependent scripts require local dataset files and have not been run as part of this integration.

## Known integration boundaries (not silently patched)
1. Role 2/3/4 each retain their original standalone implementation/import layout. Canonicalization into one importable production package remains a follow-up integration task.
2. The Role 4 physical feature extraction contains documented reconstruction choices for raw JSON conversion; see `modules/role4/feature_spec.md`.
3. Role 5 scripts expect a local `data/` directory and currently use standalone relative paths. Dataset is deliberately not included.
4. Role 6 is a proof-of-concept for tensor shapes and gradients, not trained model weights or an end-to-end classifier.
5. The complete data-to-model pipeline has not yet been executed on the full dataset.

## Data and interpretation safeguards
- Role 5's local/centralized coverage metrics describe evidence availability, not source-attribution accuracy.
- Paper-confirmed details, released-code details, and team reconstruction assumptions are distinguished in Role 4's `feature_spec.md` and Role 6's `training_notes.md`.
- Do not report prototype test passes as model accuracy or paper reproduction.
