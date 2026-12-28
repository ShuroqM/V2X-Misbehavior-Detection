# DEC-001: Initial Data Preparation + Graph Construction integration

**Status:** Accepted as an integration staging decision; not final scientific approval.

## Decisions
1. Keep Data Preparation loader/windowing as the initial source of normalized observations and one-second windows.
2. Keep Graph Construction graph construction, graph statistics, labels, and sequence builder in one graph module directory.
3. Do not commit raw JSON, ZIP archives, Parquet outputs, or model artifacts.
4. Preserve original module logic during import; do not silently refactor or alter algorithms while integrating.
5. Keep node-key mapping explicitly unresolved because `P0_NODE_KEYS.confirmed` is false.
6. Treat Data Preparation paper-mode scenario reference timestamps as provisional pending confirmation.

## Known integration caveats
- Data Preparation `windowing.py` labels windows using the binary `attacker` field and calls them `Data Replay` for this selected subset. Graph Construction uses lowercase class labels (`normal`, `data_replay`) and expects graph-level label fields. An adapter/contract check is required before a real end-to-end run.
- Graph Construction graph builder expects columns including `sender_pos_x`, `sender_pos_y`, `sender_spd`, `sender_acl`, `sender_hed`, receiver positions, and window metadata. Confirm exact feature extraction against Classification handoff before finalizing.
- Graph Construction source uses top-level imports (`from contracts import ...`). The test configuration exposes the graph directory on the Python path. A later packaging pass should convert these to package-relative imports.
- Graph Construction's real-subset test may require data not included in this code-only integration package.
