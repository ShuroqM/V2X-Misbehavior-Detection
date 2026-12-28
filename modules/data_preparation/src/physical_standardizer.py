
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "processed" / "role2"
OUTPUT_DIR = DATA_DIR / "standardized"

SPLITS = ["train", "validation", "test"]

FEATURES = [
    "position_x",
    "position_y",
    "speed_x",
    "speed_y",
    "acceleration_x",
    "acceleration_y",
    "heading",
    "distance"
]

EPSILON = 1e-12


def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()


def load_split(split):

    path = DATA_DIR / f"four_class_{split}.parquet"

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_parquet(path)

    missing = [
        col for col in FEATURES
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing features in {split}: {missing}"
        )

    return df, path


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Loading training data...")

    train, train_path = load_split("train")

    X_train = train[FEATURES].to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(X_train).all():
        raise ValueError(
            "Train contains missing or infinite features"
        )

    # Fit using ALL training receiver observations.
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0, ddof=1)

    scale = std.copy()
    scale[scale < EPSILON] = 1.0

    print("\n===== TRAIN SCALER =====")

    for i, feature in enumerate(FEATURES):
        print(
            f"{feature}: "
            f"mean={mean[i]:.8f}, "
            f"std={std[i]:.8f}"
        )

    scaler_path = OUTPUT_DIR / "physical_scaler.npz"

    np.savez(
        scaler_path,
        features=np.array(FEATURES),
        mean=mean,
        std=std,
        scale=scale,
        epsilon=EPSILON
    )

    input_hashes = {
        "train": sha256_file(train_path)
    }

    output_hashes = {}

    # Apply the frozen Train scaler to all splits.
    for split in SPLITS:

        print(f"\nProcessing {split}...")

        df, input_path = load_split(split)

        X = df[FEATURES].to_numpy(
            dtype=np.float64
        )

        if not np.isfinite(X).all():
            raise ValueError(
                f"Invalid features in {split}"
            )

        # Preserve original values.
        for feature in FEATURES:
            df[f"{feature}_raw"] = df[feature]

        # Transform using Train parameters.
        transformed = (X - mean) / scale

        df.loc[:, FEATURES] = transformed

        if not np.isfinite(
            df[FEATURES].to_numpy()
        ).all():
            raise ValueError(
                f"Invalid standardized values in {split}"
            )

        output_path = (
            OUTPUT_DIR /
            f"{split}_standardized.parquet"
        )

        df.to_parquet(
            output_path,
            index=False
        )

        # Read back and verify.
        restored = pd.read_parquet(output_path)

        assert len(restored) == len(df)

        assert np.isfinite(
            restored[FEATURES].to_numpy()
        ).all()

        for feature in FEATURES:
            assert np.allclose(
                restored[feature + "_raw"],
                df[feature + "_raw"]
            )

        input_hashes[split] = sha256_file(
            input_path
        )

        output_hashes[split] = sha256_file(
            output_path
        )

        print("Messages:", len(restored))
        print("Features:", len(FEATURES))
        print("Raw values preserved: PASSED")
        print("Parquet verification: PASSED")

    # Verify Train mean and standard deviation.
    train_scaled = pd.read_parquet(
        OUTPUT_DIR / "train_standardized.parquet"
    )

    train_values = train_scaled[
        FEATURES
    ].to_numpy(dtype=np.float64)

    assert np.allclose(
        train_values.mean(axis=0),
        0,
        atol=1e-8
    )

    assert np.allclose(
        train_values.std(axis=0, ddof=1),
        1,
        atol=1e-8
    )

    print("\nTrain Standardization: PASSED")

    output_hashes["scaler"] = sha256_file(
        scaler_path
    )

    manifest = {
        "population": "All Train receiver observations",
        "fit_split": "Train",
        "fit_observations": len(train),
        "features": FEATURES,
        "standard_deviation": "Population (ddof=1)",
        "epsilon": EPSILON,
        "formula": "(x - mean) / scale",
        "zero_variance_rule": "scale = 1",
        "mean": mean.tolist(),
        "std": std.tolist(),
        "scale": scale.tolist(),
        "input_sha256": input_hashes,
        "output_sha256": output_hashes
    }

    manifest_path = OUTPUT_DIR / "manifest.json"

    with open(
        manifest_path,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            manifest,
            f,
            indent=4
        )

    print("\n===== STANDARDIZATION COMPLETED =====")
    print("Scaler:", scaler_path)
    print("Manifest:", manifest_path)
    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
