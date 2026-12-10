# Role 5 — Data Replay Attribution Pilot

This folder preserves Role 5 source scripts and compact pilot outputs. The original raw dataset is intentionally not included.

## Run requirements
Install `pandas` for `window_analysis.py`. The other scripts use the Python standard library.

## Dataset placement
The scripts expect a local `data/` directory with `Train/`, `Validation/`, and `Test/` under the Role 5 working directory. Do not commit the dataset. Place the dataset locally (or configure a local path in a future refactor) before running data-dependent scripts.

Run scripts from this folder, for example: `python src/inspect_data.py`. `batch_matching.py` and `replay_matching.py` also require `outputs/attribution_sample.csv`.

## Interpretation
See `outputs/attribution_pilot.md`. Reported 46% local and 79% centralized coverage are evidence-availability coverage on a 100-message pilot, **not attribution accuracy**.
