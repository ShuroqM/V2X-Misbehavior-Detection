# Attribution — Data Replay Attribution Pilot

This folder preserves Attribution source scripts and compact pilot outputs. The original raw dataset is intentionally not included.

## Run requirements
Install `pandas` for `window_analysis.py`. The other scripts use the Python standard library.

## Dataset placement
The scripts expect a local `data/` directory with `Train/`, `Validation/`, and `Test/` under the Attribution working directory. Do not commit the dataset. Place the dataset locally (or configure a local path in a future refactor) before running data-dependent scripts.

Run scripts from this folder, for example: `python src/inspect_data.py`. `batch_matching.py` and `replay_matching.py` also require `outputs/role5_sample.csv`.

## Interpretation
See `outputs/role5_pilot.md`. Reported 46% local and 79% centralized coverage are evidence-availability coverage on a 100-message pilot, **not role5 accuracy**.
