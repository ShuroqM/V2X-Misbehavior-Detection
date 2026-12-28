# V2X Misbehavior Detection — Week 2 Integrated Source

This repository combines the Week 1 integration baseline with the latest Week 2 deliverables for Roles 2–6. Each role is preserved under `modules/roleN/`; Week 1 shared package code remains under `src/v2x_misbehavior/`.

## Setup

Python 3.10+ is required. Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For Role 6, install the PyTorch/PyG build compatible with your machine and Python/CUDA version using the official PyTorch Geometric installation instructions before running its training scripts.

## Run tests

```bash
python run_week2_tests.py
```

## Role entry points

- Role 2: `modules/role2/src/` — inspect `four_class_loader.py`, `four_class_windowing.py`, `physical_standardizer.py`, and `validation_summary.md`.
- Role 3: `modules/role3/run_approved_pipeline.py` and `modules/role3/run_real_subset.py`. Read `modules/role3/README.md` first.
- Role 4: `modules/role4/pipeline.py`, `modules/role4/final_test.py`; see `modules/role4/README.md`.
- Role 5: `modules/role5/phase2/src/`; see its evaluation protocol and development report.
- Role 6: `modules/role6/train_gat.py`, `modules/role6/train_bilstm.py`, and `modules/role6/export_test.py`; see its README and training notes.

## Current release status

This is a Week 2 integrated **source and test release**. It is not represented as a completed end-to-end trained system yet. In the current build environment, the combined run reached 364 passed and 4 skipped. The remaining 10 Role 3 approved-input test outcomes (8 errors and 2 failures) were blocked by the absence of the `pyarrow` runtime dependency; `pyarrow` is already declared in `requirements.txt`. Re-run `python run_week2_tests.py` after installing the declared dependencies. The full dataset-to-final-prediction orchestration and final frozen Test evaluation remain to be executed. See `docs/WEEK2_INTEGRATION_STATUS.md` and `docs/ROLE_HANDOFF_MAP.md`.

## Data policy

Place licensed source datasets locally under the documented data paths; do not commit raw datasets, generated Parquet files, checkpoints, embeddings, credentials, or local virtual environments.
