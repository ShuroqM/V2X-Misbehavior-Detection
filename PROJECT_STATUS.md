# Project Status — Week 2 Integrated Source Release

## Included
- Week 1 integration baseline retained.
- Week 2 submissions for Roles 2–6 integrated under `modules/roleN/`.
- Shared Data Preparation/3 package retained under `src/v2x_misbehavior/`.
- Role handoff map, source manifest, integration notes, and Week 2 status documentation added.
- Combined test runner available as `python run_week2_tests.py`.

## Current verification
- 364 tests passed and 4 were skipped in the available build environment.
- 10 Graph Construction approved-input tests could not complete because `pyarrow` was unavailable in that environment; it is declared in `requirements.txt`.
- Install dependencies and rerun the full suite before treating the release as fully test-verified.

## Remaining before claiming a complete executable research pipeline
- Run the approved data preparation and Parquet handoff using the actual dataset.
- Execute Data Preparation → Graph Construction on the same approved Train/Validation/Test splits.
- Train and export GAT/BiLSTM embeddings with ID manifests.
- Verify one-to-one alignment of embeddings and physical features.
- Execute physical-only and fused evaluation together in the single frozen final Test run.
- Run Attribution role5 evaluation separately and report its metrics separately.
- Record final outputs, environment versions, and reproduction commands.

This is an integrated Week 2 source and test release, not a claim that full training, final evaluation, or the final Test run has been completed.
