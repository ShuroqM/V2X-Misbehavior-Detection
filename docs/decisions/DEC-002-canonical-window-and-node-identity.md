# DEC-002 — Canonical windowing and node identity

Status: Confirmed team decisions

## Windowing
- Canonical production convention: `floored`.
- Timestamp field: `rcvTime`.
- Origin: floor the minimum `rcvTime` to a whole second for each scenario/run partition as implemented by the approved Role 2 paper-windowing path.
- `audit` remains available only for historical diagnostics, regression tests, and comparisons. It must not be used to generate final model inputs or reported final metrics.

## Node identity
- `sender_id` and receiver filename ID share one node-key namespace.
- This is a team-approved project contract. Diagnostic match coverage is recorded as a limitation/evidence item and does not reopen the decision.

## Downstream rule
- Role 3 production handoff, Role 6 graph export/training, and any final Role 4/Role 5 evaluation must consume `floored` artifacts and matching IDs.
- Any historical artifact generated under `audit` must be clearly marked non-canonical and must not be mixed with `floored` artifacts.
