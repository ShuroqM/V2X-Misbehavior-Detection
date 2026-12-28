
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "processed" / "role2"
OUTPUT_DIR = INPUT_DIR / "standardized_circular"

SPLITS = {
    "train": 150804,
    "validation": 71908,
    "test": 177036
}

FEATURES = [
    "position_x", "position_y",
    "speed_x", "speed_y",
    "acceleration_x", "acceleration_y",
    "sin_heading", "cos_heading",
    "distance"
]


def main():

    with open(
        OUTPUT_DIR / "manifest_circular.json",
        encoding="utf-8"
    ) as f:
        manifest = json.load(f)

    mean = np.array(manifest["mean"])
    scale = np.array(manifest["scale"])

    assert manifest["fit_split"] == "Train"
    assert manifest["fit_observations"] == 150804
    assert manifest["features"] == FEATURES

    for split, expected in SPLITS.items():

        print(f"\n===== {split.upper()} =====")

        df = pd.read_parquet(
            OUTPUT_DIR /
            f"{split}_circular_standardized.parquet"
        )

        original = pd.read_parquet(
            INPUT_DIR / f"four_class_{split}.parquet"
        )

        assert len(df) == expected
        assert len(original) == expected

        # Feature integrity
        X = df[FEATURES].to_numpy(dtype=float)

        assert np.isfinite(X).all()

        # Original heading preservation
        assert np.allclose(
            df["heading_raw"],
            original["heading"]
        )

        # Circular transformation verification
        radians = np.deg2rad(
            np.mod(df["heading_raw"].to_numpy(), 360)
        )

        assert np.allclose(
            df["sin_heading_raw"],
            np.sin(radians)
        )

        assert np.allclose(
            df["cos_heading_raw"],
            np.cos(radians)
        )

        # Verify frozen Train scaler
        raw_features = np.column_stack([
            df["position_x_raw"],
            df["position_y_raw"],
            df["speed_x_raw"],
            df["speed_y_raw"],
            df["acceleration_x_raw"],
            df["acceleration_y_raw"],
            df["sin_heading_raw"],
            df["cos_heading_raw"],
            df["distance_raw"]
        ])

        expected_values = (
            raw_features - mean
        ) / scale

        assert np.allclose(
            X,
            expected_values,
            atol=1e-9
        )

        # Class distribution preservation
        assert df["class_id"].value_counts().sort_index().equals(
            original["class_id"].value_counts().sort_index()
        )

        print("Message count: PASSED")
        print("Feature integrity: PASSED")
        print("Heading preservation: PASSED")
        print("Circular encoding: PASSED")
        print("Train scaler consistency: PASSED")
        print("Class distribution: PASSED")

        if split == "train":

            assert np.allclose(
                X.mean(axis=0), 0, atol=1e-8
            )

            assert np.allclose(
                X.std(axis=0, ddof=0), 1, atol=1e-8
            )

            print("Train mean/std: PASSED")

        print("VALIDATION: PASSED")

    print("\nALL CIRCULAR VALIDATIONS PASSED")


if __name__ == "__main__":
    main()
