# V2X Misbehavior Detection — Integrated Research Implementation

This repository implements a four-class V2X misbehavior-detection workflow using the available Normal, CPO, CSO and Data Replay data. The MATLAB experiment scripts supplied with the research paper are the reference for the baseline methodology. Dataset size and resulting metrics may differ because the available dataset is not the authors' curated split.

## Functional layout

- `modules/data_preparation/` — JSON loading, physical-feature extraction, four-class labels, Train-fitted standardization and paper-compatible windowing.
- `modules/graph_sequence/` — graph construction, 34 graph statistics, sequence construction and consistency-feature extension.
- `modules/neural_models/` — authors-style GAT and BiLSTM architectures, training and embedding export.
- `modules/classification/` — temporal descriptors, physical/fused feature assembly, bagged-tree selection and final evaluation.
- `modules/attribution/` — separate sender-attribution research extension; it is not mixed into the detection baseline.
- `src/v2x_misbehavior/` — shared package contracts and reusable data/graph utilities.
- `data/raw/` — Reserved for optional local raw-data storage; not the active dataset path.

## Environment

Python 3.10+. Install the common dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install a PyTorch and PyTorch-Geometric build compatible with your Python, OS and CUDA version before running neural training. Do not install a random CUDA wheel; use the official PyTorch selector and matching PyG instructions.

## Tests

```powershell
python run_week2_tests.py
```

## Data placement

The four source scenario folders must be placed under:

```text
modules/data_preparation/data/
├── InTAS_highway_2/
├── InTAS_highway_2_constantPositionOffset/
├── InTAS_highway_2_constantSpeedOffset/
└── InTAS_highway_2_dataReplay/
```

Each scenario must retain its original split structure:

```text
Train/
Validation/
Test/
```

Keep the original JSON files and split assignments unchanged. Do not merge or reshuffle the splits.

**Important:** `modules/data_preparation/data/` is local-only and must never be committed or pushed to GitHub. The repository's `.gitignore` excludes this directory.

## Baseline stages

1. Load and validate the four scenarios with `modules/data_preparation/src/four_class_loader.py`.
2. Fit physical normalization on Train only with `physical_standardizer.py` (sample standard deviation, `ddof=1`) and apply it unchanged to Validation/Test.
3. Generate the paper-compatible window tables with `four_class_windowing.py`.
4. Build graphs and ten-window sequences with `modules/graph_sequence/run_approved_pipeline.py`.
5. Train the authors-style GAT using `modules/neural_models/train_gat.py`.
6. Train the BiLSTM using `modules/neural_models/train_bilstm.py`, then export Test embeddings once after the model/scalers are frozen.
7. Select bagged-tree settings on Validation with `modules/classification/develop.py`; evaluate the frozen Test set with `modules/classification/final_test.py`.

The stage scripts accept explicit input/output paths. Their exact commands and file contracts are documented in the corresponding functional module READMEs. Test is not used for tuning. Attribution is evaluated separately and must not alter baseline features, labels, splits, or predictions.

## Methodology fidelity notes

- Physical-message normalization: sample SD (`ddof=1`), matching MATLAB `std(X,0,...)`.
- GAT embedding normalization: sample SD (`ddof=1`), fitted on Train only.
- Graph-statistic scaling and temporal descriptor standard deviation: sample SD (`ddof=1`), matching MATLAB `std(X,0,...)`.
- Sender/receiver IDs are retained for graph identity and alignment, not supplied as numeric predictive features.
- Window/sequence labels preserve the four classes. A sequence containing multiple attack types is excluded as specified by the reference implementation rather than forced into one class.
- Results are not expected to numerically reproduce the paper because the data population differs.

## Verification status

The unit/integration suite is available through `run_week2_tests.py`. A passing test suite does not by itself mean a full model has been trained on your local raw dataset. The final experiment is complete only after the stages above have run successfully and the generated manifests, alignment checks and final Test report have been reviewed.
