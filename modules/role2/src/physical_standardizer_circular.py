
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "processed" / "role2"
OUTPUT_DIR = DATA_DIR / "standardized_circular"

SPLITS = ["train", "validation", "test"]

SOURCE_FEATURES = [
    "position_x",
    "position_y",
    "speed_x",
    "speed_y",
    "acceleration_x",
    "acceleration_y",
    "heading",
    "distance"
]

LINEAR_FEATURES = [
    "position_x",
    "position_y",
    "speed_x",
    "speed_y",
    "acceleration_x",
    "acceleration_y",
    "distance"
]

FEATURES = [
    "position_x",
    "position_y",
    "speed_x",
    "speed_y",
    "acceleration_x",
    "acceleration_y",
    "sin_heading",
    "cos_heading",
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
        col for col in SOURCE_FEATURES
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing features in {split}: {missing}"
        )

    return df, path


def build_features(df):

    linear = df[LINEAR_FEATURES].to_numpy(
        dtype=np.float64
    )

    heading = pd.to_numeric(
        df["heading"], errors="raise"
    ).to_numpy(dtype=np.float64)

    if not np.isfinite(linear).all():
        raise ValueError("Invalid physical features")

    if not np.isfinite(heading).all():
        raise ValueError("Invalid heading values")

    radians = np.deg2rad(np.mod(heading, 360.0))

    sin_heading = np.sin(radians)
    cos_heading = np.cos(radians)

    X = np.column_stack([
        linear[:, :6],
        sin_heading,
        cos_heading,
        linear[:, 6]
    ])

    return X, sin_heading, cos_heading


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Loading training data...")

    train, train_path = load_split("train")

    X_train, sin_train, cos_train = build_features(
        train
    )

    if not np.isfinite(X_train).all():
        raise ValueError("Invalid training features")

    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0, ddof=0)

    scale = std.copy()
    scale[scale < EPSILON] = 1.0

    print("\n===== CIRCULAR TRAIN SCALER =====")

    for i, feature in enumerate(FEATURES):
        print(
            f"{feature}: "
            f"mean={mean[i]:.8f}, "
            f"std={std[i]:.8f}"
        )

    scaler_path = OUTPUT_DIR / "physical_scaler_circular.npz"

    np.savez(
        scaler_path,
        features=np.array(FEATURES),
        source_features=np.array(SOURCE_FEATURES),
        mean=mean,
        std=std,
        scale=scale,
        epsilon=EPSILON
    )

    input_hashes = {}
    output_hashes = {}

    for split in SPLITS:

        print(f"\nProcessing {split}...")

        df, input_path = load_split(split)

        X, sin_heading, cos_heading = build_features(df)

        if not np.isfinite(X).all():
            raise ValueError(
                f"Invalid features in {split}"
            )

        # Preserve all original physical values.
        for feature in SOURCE_FEATURES:
            df[f"{feature}_raw"] = df[feature].to_numpy(
                copy=True
            )

        # Preserve the derived circular values.
        df["sin_heading_raw"] = sin_heading
        df["cos_heading_raw"] = cos_heading

        # Apply the frozen Train scaler.
        transformed = (X - mean) / scale

        if not np.isfinite(transformed).all():
            raise ValueError(
                f"Invalid standardized values in {split}"
            )

        for i, feature in enumerate(FEATURES):
            df[feature] = transformed[:, i]

        output_path = (
            OUTPUT_DIR /
            f"{split}_circular_standardized.parquet"
        )

        df.to_parquet(
            output_path,
            index=False
        )

        restored = pd.read_parquet(output_path)

        assert len(restored) == len(df)

        assert np.isfinite(
            restored[FEATURES].to_numpy()
        ).all()

        for feature in SOURCE_FEATURES:
            assert np.allclose(
                restored[f"{feature}_raw"],
                df[f"{feature}_raw"]
            )

        assert np.allclose(
            restored["sin_heading_raw"],
            sin_heading
        )

        assert np.allclose(
            restored["cos_heading_raw"],
            cos_heading
        )

        input_hashes[split] = sha256_file(input_path)
        output_hashes[split] = sha256_file(output_path)

        print("Messages:", len(restored))
        print("Features:", len(FEATURES))
        print("Original values preserved: PASSED")
        print("Circular values preserved: PASSED")
        print("Parquet verification: PASSED")

    # Verify Train standardization.
    train_scaled = pd.read_parquet(
        OUTPUT_DIR / "train_circular_standardized.parquet"
    )

    train_values = train_scaled[
        FEATURES
    ].to_numpy(dtype=np.float64)

    expected_std = np.where(std < EPSILON, 0.0, 1.0)

    assert np.allclose(
        train_values.mean(axis=0),
        0,
        atol=1e-8
    )

    assert np.allclose(
        train_values.std(axis=0, ddof=0),
        expected_std,
        atol=1e-8
    )

    print("\nCircular Train Standardization: PASSED")

    output_hashes["scaler"] = sha256_file(scaler_path)

    manifest = {
        "experiment": "Circular Heading",
        "population": "All Train receiver observations",
        "fit_split": "Train",
        "fit_observations": len(train),
        "source_features": SOURCE_FEATURES,
        "features": FEATURES,
        "heading_unit": "degrees",
        "heading_transform": [
            "sin(deg2rad(heading mod 360))",
            "cos(deg2rad(heading mod 360))"
        ],
        "standard_deviation": "Population (ddof=0)",
        "epsilon": EPSILON,
        "formula": "(x - mean) / scale",
        "zero_variance_rule": "scale = 1",
        "mean": mean.tolist(),
        "std": std.tolist(),
        "scale": scale.tolist(),
        "input_sha256": input_hashes,
        "output_sha256": output_hashes
    }

    manifest_path = OUTPUT_DIR / "manifest_circular.json"

    with open(
        manifest_path,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(manifest, f, indent=4)

    print("\n===== CIRCULAR STANDARDIZATION COMPLETED =====")
    print("Scaler:", scaler_path)
    print("Manifest:", manifest_path)
    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
