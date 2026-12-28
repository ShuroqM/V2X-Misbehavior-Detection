
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "processed" / "role2"
OUTPUT = DATA / "scaler_audit"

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

KEYS = ["split", "run", "messageID"]

OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(
    DATA / "four_class_train.parquet"
)

# Check required columns
required = FEATURES + KEYS

missing = [
    col for col in required
    if col not in df.columns
]

if missing:
    raise ValueError(f"Missing columns: {missing}")

# Convert features to numeric
df[FEATURES] = df[FEATURES].apply(
    pd.to_numeric, errors="coerce"
)

if not np.isfinite(df[FEATURES].to_numpy()).all():
    raise ValueError("Invalid or missing feature values")

# ==================================
# 1. Check duplicate feature consistency
# ==================================

print("\n===== DUPLICATE FEATURE AUDIT =====")

grouped = df.groupby(KEYS)[FEATURES]

ranges = grouped.agg(["min", "max"])

audit_rows = []

for feature in FEATURES:

    minimum = ranges[(feature, "min")]
    maximum = ranges[(feature, "max")]

    difference = maximum - minimum

    variable = ~np.isclose(
        minimum,
        maximum,
        rtol=1e-9,
        atol=1e-9
    )

    audit_rows.append({
        "feature": feature,
        "unique_transmissions": len(ranges),
        "variable_transmissions": int(variable.sum()),
        "max_difference": float(difference.max())
    })

    print(
        f"{feature}: "
        f"{int(variable.sum())} transmissions vary "
        f"across receivers"
    )

consistency = pd.DataFrame(audit_rows)

consistency.to_csv(
    OUTPUT / "duplicate_feature_consistency.csv",
    index=False
)

# ==================================
# 2. Option A: All observations
# ==================================

option_a = df[FEATURES].agg(
    ["mean", "std"]
).T

option_a.columns = [
    "A_mean",
    "A_std"
]

# ==================================
# 3. Option B: One row per transmission
# ==================================

unique = df.drop_duplicates(
    subset=KEYS,
    keep="first"
).copy()

option_b = unique[FEATURES].agg(
    ["mean", "std"]
).T

option_b.columns = [
    "B_mean",
    "B_std"
]

# ==================================
# 4. Compare both populations
# ==================================

comparison = option_a.join(option_b)

comparison["mean_difference"] = (
    comparison["B_mean"] - comparison["A_mean"]
)

comparison["mean_change_percent"] = np.where(
    comparison["A_mean"].abs() > 1e-12,
    comparison["mean_difference"]
    / comparison["A_mean"].abs() * 100,
    np.nan
)

comparison["std_difference"] = (
    comparison["B_std"] - comparison["A_std"]
)

comparison["std_change_percent"] = np.where(
    comparison["A_std"].abs() > 1e-12,
    comparison["std_difference"]
    / comparison["A_std"].abs() * 100,
    np.nan
)

comparison.to_csv(
    OUTPUT / "scaler_population_comparison.csv"
)

# ==================================
# 5. Results
# ==================================

print("\n===== POPULATION SIZES =====")

print("Option A:", len(df))
print("Option B:", len(unique))

print("\n===== SCALER COMPARISON =====")

print(comparison.round(6).to_string())

print("\n===== OUTPUT FILES =====")

print(
    OUTPUT / "duplicate_feature_consistency.csv"
)

print(
    OUTPUT / "scaler_population_comparison.csv"
)

print("\nAUDIT COMPLETED")
print("Option B uses first observation per identity.")
print("Option B is provisional until feature consistency is reviewed.")
