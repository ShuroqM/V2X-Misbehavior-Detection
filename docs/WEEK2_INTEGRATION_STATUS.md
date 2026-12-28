# Week 2 Integration Status

## Source of truth
This release is assembled from the Week 1 `integration` repository plus the latest Week 2 role submissions available in the conversation files on 2026-12-28. Week 1 is retained as the baseline; Week 2 code is placed under `modules/roleN/` to preserve ownership and avoid silently overwriting prior implementations.

| Role | Owner | Source submission | Integrated location |
|---|---|---|---|
| Role 2 | Raafat | `V2X_Project_updated.zip` | `modules/role2/` |
| Role 3 | Moaz | `V2X_role3_v2_6.zip` | `modules/role3/` |
| Role 4 | Mostafa | `role4_v2x.zip` | `modules/role4/` |
| Role 5 | Abdelrahman | `V2X_Role5 (2).zip` | `modules/role5/` |
| Role 6 | Mariam | `role6_real_data_stage.zip` | `modules/role6/` |

## Validation executed in this build environment
Combined Week 1 baseline and Week 2 role tests were run using `python run_week2_tests.py` with `--import-mode=importlib` to avoid duplicate test-module names. Result in this build environment: **364 passed, 4 skipped, 2 failed, 8 errors**. All 10 non-passing outcomes in `modules/role3/tests/test_approved_input.py` have the same root cause: `pyarrow` is not installed in this build environment, so pandas cannot write/read the Parquet fixtures. `pyarrow` is already declared in the root `requirements.txt`; network restrictions prevented installing it here. Re-run the full test command after installing the root requirements. The four skips are reported by pytest; inspect their skip reasons in the test output.

## Important distinction
This is an integrated Week 2 source release with independently passing role test suites. It is **not yet a verified single-command full research pipeline**. The components still have role-specific entry points and artifact contracts. A full end-to-end run must verify the actual dataset paths, create standardized Parquet files, build the approved graph/sequence artifacts, export ID-aligned GAT/BiLSTM embeddings, and run physical-only and fused evaluation. No final Test result is claimed by this release.

## Existing decisions carried forward
- `floored` is the authoritative Role 3 graph/window artifact convention.
- Receive time is used as the timestamp field in the paper's stated window formula.
- Role 3 graph statistics use sample standard deviation (`ddof=1`).
- The paper's final Test protocol remains frozen; do not use Test for tuning.

## Data and generated artifacts
Raw datasets, large Parquet outputs, `.pt` checkpoints, `.npz` generated arrays, and local environments are intentionally excluded from this source ZIP. Generate them locally using the role scripts and documented inputs.
