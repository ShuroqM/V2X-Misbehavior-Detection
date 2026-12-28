
# V2X Misbehavior Detection — Integrated Research Implementation

This repository implements a four-class V2X misbehavior-detection workflow using the available Normal, Constant Position Offset (CPO), Constant Speed Offset (CSO), and Data Replay data.

The MATLAB experiment scripts supplied with the research paper are used as the reference for the baseline methodology. Dataset size, data distribution, and resulting metrics may differ because the available dataset is not necessarily identical to the authors' curated dataset and experimental split.

## Functional Layout

- `modules/data_preparation/` — JSON loading, physical-feature extraction, four-class labels, Train-fitted standardization, and paper-compatible windowing.
- `modules/graph_sequence/` — Graph construction, 34 graph statistics, sequence construction, and consistency-feature extensions.
- `modules/neural_models/` — Authors-style GAT and BiLSTM architectures, training, and embedding export.
- `modules/classification/` — Temporal descriptors, physical/fused feature assembly, Bagged Trees model selection, and final evaluation.
- `modules/attribution/` — Separate sender-attribution research extension; it is not mixed into the detection baseline.
- `src/v2x_misbehavior/` — Shared package contracts and reusable data/graph utilities.
- `data/raw/` — Reserved for optional local raw-data storage; not the active dataset path.

## Environment

The team baseline was executed using the following environment:

| Component | Version / Configuration |
|---|---|
| Operating System | Windows 11 |
| Python | 3.13.9 |
| PyTorch | 2.16.0+cu132 |
| NumPy | 2.5.5 |
| scikit-learn | 1.10.0 |
| GAT device | CUDA |
| BiLSTM device | CPU |
| Random seed | 2022 |

These are the versions used for the reported team run. Other environments may require compatible PyTorch and PyTorch-Geometric builds.

### Installation

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install a PyTorch and PyTorch-Geometric build compatible with your Python version, operating system, and CUDA configuration before running neural training.

Do not install an arbitrary CUDA wheel. Use the official PyTorch installation selector and the corresponding PyTorch-Geometric installation instructions.

## Tests

The repository provides a test entry point:

```powershell
python run_week2_tests.py
```

A passing test suite verifies the tests included in that run. It does not, by itself, prove that the complete pipeline has been reproduced on a new machine.

## Dataset Placement

The original dataset is not included in this repository. Each team member must obtain the same source dataset separately.

Place the four source scenario folders under:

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

## Baseline Pipeline Stages

Run the baseline stages in the following order:

1. **Four-class data loading and validation**

   `modules/data_preparation/src/four_class_loader.py`

2. **Physical-feature standardization**

   `modules/data_preparation/src/physical_standardizer.py`

   Fit the scaler on Train only and apply it unchanged to Validation and Test.

3. **Paper-compatible window generation**

   `modules/data_preparation/src/four_class_windowing.py`

4. **Graph construction and ten-window sequence preparation**

   `modules/graph_sequence/run_approved_pipeline.py`

5. **GAT training and graph embedding export**

   `modules/neural_models/train_gat.py`

6. **BiLSTM training and sequence embedding export**

   `modules/neural_models/train_bilstm.py`

   Export Test embeddings only after the model and scalers have been frozen, using the dedicated Test export procedure.

7. **Bagged Trees model selection**

   `modules/classification/develop.py`

   Select model settings using Validation data only.

8. **Final Test evaluation**

   `modules/classification/final_test.py`

   Evaluate the frozen configuration. Do not use Test results for model tuning or parameter selection.

The scripts accept explicit input and output paths. Refer to the functional module READMEs for exact commands, arguments, and file contracts.

The current team baseline used the `floored` graph convention and random seed 2022.

The sender-attribution extension is evaluated separately and must not alter baseline features, labels, splits, or predictions.

## Methodology Fidelity Notes

- Physical-message normalization uses sample standard deviation (`ddof=1`), matching MATLAB `std(X,0,...)`.
- GAT embedding normalization uses sample standard deviation (`ddof=1`) and is fitted on Train only.
- Graph-statistic scaling uses sample standard deviation (`ddof=1`) and is fitted using valid Train graphs only.
- Temporal descriptor standard deviation uses sample standard deviation (`ddof=1`).
- Each sequence contains ten windows.
- Each window contains 34 graph statistics.
- The physical branch uses 170 temporal descriptors: mean, standard deviation, minimum, maximum, and last value for each of the 34 statistics.
- The GAT produces 64-dimensional graph embeddings.
- The BiLSTM produces 128-dimensional sequence embeddings.
- The fused classification branch uses 298 features: 170 physical descriptors plus 128 BiLSTM embedding features.
- Sender/receiver IDs are retained for graph identity and alignment, not supplied as numeric predictive features.
- Window and sequence labels preserve the four classes. A sequence containing multiple attack types is excluded according to the adopted reference procedure rather than forced into one class.
- Final Bagged Trees models use 800 estimators and are fitted on Train only.
- Model settings are selected using Validation data. Test is reserved for final evaluation.

## Current Team Baseline Results

The complete baseline pipeline has been executed successfully in the team's local environment.

The final Test evaluation contains 17,396 ten-window sequences.

| Model | Number of Features | Accuracy | Macro-F1 (mean of per-class F1) |
|---|---:|---:|---:|
| Physical-only | 170 | 32.25% | 27.19% |
| Fused | 298 | 29.52% | 25.43% |

The separately calculated paper-formula Macro-F1 values are:

- Physical-only: 41.54%
- Fused: 44.00%

These paper-formula values are not the arithmetic mean of the four class-specific F1 scores and must be reported separately.

The current results are the team's experimental results, not results copied from the reference paper.

The current classification performance is limited, particularly for Constant Speed Offset (CSO). The fused model improves Data Replay F1 but does not improve overall accuracy or the arithmetic mean of per-class F1.

Further investigation of dataset differences, model generalization, and class-wise prediction behavior is pending.

## Reproduction and Expected Outputs

To reproduce the team's baseline:

1. Clone the repository.
2. Install the required Python dependencies and compatible PyTorch/PyTorch-Geometric builds.
3. Obtain the original dataset separately.
4. Place the four scenario folders in `modules/data_preparation/data/`.
5. Preserve the original Train, Validation, and Test assignments.
6. Follow the stage-specific commands in the functional module READMEs.
7. Execute the stages in the order listed above.
8. Review generated manifests, alignment checks, model logs, and the final Test report.

The pipeline generates intermediate and final artifacts, including:

- Standardized physical-feature files and scaler manifests.
- Paper-compatible window tables.
- Graph and sequence handoff files.
- GAT and BiLSTM model checkpoints.
- Train, Validation, and Test embeddings.
- Frozen classification configuration.
- Final Test metrics and confusion matrices.

Reproducing identical numerical results requires the same dataset files, split assignments, configuration, software versions, and compatible execution environment. Small numerical differences may occur across hardware and software environments.

## Verification Status

The main end-to-end pipeline has been executed successfully on the team's local environment, including:

- Four-class data loading and validation.
- Physical-feature standardization.
- Paper-compatible windowing.
- Graph construction and sequence generation.
- GAT training and embedding export.
- BiLSTM training and embedding export.
- Bagged Trees model selection on Validation.
- Final evaluation on the frozen Test split.

The final Test report and associated model/configuration artifacts were generated and retained locally.

The current classification results are limited and require further investigation. Pipeline execution completion does not imply that the detection performance is satisfactory.

A clean-clone reproduction test on another machine has not yet been documented as completed. Therefore, the repository provides the implementation and instructions needed for reproduction, while successful execution on a separate machine remains to be verified.

## Local Outputs and Data Policy

The original dataset, generated intermediate data, model checkpoints, embeddings, and experiment outputs are local artifacts and are not required to be committed to the repository.

The following directories contain local data or generated outputs and should remain excluded from Git unless there is a specific, reviewed reason to publish selected artifacts:

- `modules/data_preparation/data/`
- `modules/data_preparation/processed/`
- `modules/graph_sequence/handoff/`
- `modules/neural_models/graphs/`
- `modules/neural_models/runs/`
- `modules/classification/final_test_out/`

Keep local backups of important experiment outputs and final reports.

## Access and Collaboration

The repository can be shared for viewing and cloning without granting collaborators write access.

Users with read-only access can inspect the source code and clone the repository. They cannot push changes to the original repository unless they are granted write permission.

Anyone reproducing the experiment must provide their own authorized copy of the dataset and configure a compatible local environment.