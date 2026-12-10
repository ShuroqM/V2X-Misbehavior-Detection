# V2X Misbehavior Detection — Integrated Repository

This repository consolidates the current deliverables from Roles 2–6 and the Project Lead integration scaffold. It is an integration workspace, not a claim that the full research pipeline has completed end-to-end training.

## Repository map
- `src/v2x_misbehavior/data/`: Role 2 loader and windowing.
- `src/v2x_misbehavior/graph/`: Role 3 graph construction, graph statistics, labels, and sequences.
- `src/v2x_misbehavior/features/`: integrated physical feature extraction copy.
- `modules/role4/`: preserved Role 4 feature engineering, preprocessing, temporal features, Bagged Trees, metrics, leakage guard, and tests.
- `modules/role5/`: Role 5 Data Replay attribution pilot source and compact outputs; no raw dataset.
- `modules/role6/`: Role 6 GAT/BiLSTM proof-of-concept and shape tests.
- `docs/`: integration notes, specs, and decisions.

## Quick start
Use Python 3.12 or 3.13 in a virtual environment. Install the dependencies needed by each role separately:

```bash
pip install -r requirements-role2.txt
pip install -r requirements-role4.txt
pip install -r requirements-role6.txt
```

Role 5 data-dependent scripts additionally need `pandas` (`pip install -r requirements-role5.txt`) and a local dataset directory. Role 6 requires PyTorch; optional PyTorch Geometric is not mandatory for the plain-PyTorch prototype.

## Tests
Run each suite from its own folder to preserve the original standalone import layout:

```bash
# Root: Role 2 + Role 3 integrated tests
python -m pytest -q

# Role 4
cd modules/role4
python -m pytest -q

# Role 6
cd ../role6
python -m pytest -q test_shapes.py
```

Role 5 scripts are data-analysis utilities and currently do not include an automated test suite.

## Current validation boundary
- Role 2 + Role 3 unit tests: 118 passed, 1 skipped in this environment.
- Role 4 and Role 6 suites must be run in environments with their declared dependencies.
- Role 6 is a shape/proof-of-concept implementation; no trained weights or project performance results are included.
- Role 5 is a 100-message attribution evidence pilot; coverage is not accuracy.
- A complete end-to-end run on the full dataset and model training has not yet been performed.

## Data policy
Do not commit raw JSON receiver logs, full dataset archives, large Parquet exports, model checkpoints, virtual environments, or secrets. Use `data/raw/` locally; only commit small, anonymized fixtures explicitly approved for tests.

## Integration notes
See `docs/INTEGRATION_NOTES.md`, `docs/decisions/DEC-001-initial-integration.md`, and each role's README/specification. Assumptions and unresolved interfaces are documented rather than silently presented as paper-confirmed facts.
