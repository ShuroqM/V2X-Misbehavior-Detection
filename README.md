# V2X Misbehavior Detection

Integrated foundation: Role 2 (data loading and 1-second windowing) + Role 3 (communication graphs, graph statistics, labels, and sequence construction).

## Current status
- Role 2 source and its windowing tests imported.
- Role 3 source and unit tests imported.
- Raw JSON data and generated Parquet files are intentionally excluded.
- Integration is not yet end-to-end validated on the full dataset.
- Node-key mapping remains an open P0 decision (`P0_NODE_KEYS.confirmed = False`).
- Scenario reference timestamps used in Role 2 paper mode are provisional; do not treat them as confirmed paper values.

## Layout
- `src/v2x_misbehavior/data/`: Role 2 loader and windowing.
- `src/v2x_misbehavior/graph/`: Role 3 graph, statistics, labels, sequence modules.
- `tests/unit/`: imported tests.
- `docs/specs/`: Role 2 schema and validation notes.
- `data/raw/`, `data/processed/`: local-only data locations; contents ignored by Git.

## Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -e ".[test]"
pytest -q
```

The modules are preserved from their submitted versions. Their imports currently rely on pytest's configured module paths; package-relative import cleanup is a later integration task, not silently applied here.
