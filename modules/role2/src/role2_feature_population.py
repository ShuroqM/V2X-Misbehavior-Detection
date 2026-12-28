
from pathlib import Path
import pandas as pd
import numpy as np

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

unique = df.drop_duplicates(
    subset=KEYS,
    keep="first"
)

results = []

for feature in FEATURES:

    if feature == "distance":
        population = df[feature]
        source = "All receiver observations"

    else:
        population = unique[feature]
        source = "Unique transmissions"

    population = pd.to_numeric(
        population,
        errors="coerce"
    )

    if not np.isfinite(population).all():
        raise ValueError(
            f"Invalid values in {feature}"
        )

    results.append({
        "feature": feature,
        "population": source,
        "count": len(population),
        "mean": population.mean(),
        "std": population.std(ddof=1),
        "min": population.min(),
        "max": population.max()
    })

result = pd.DataFrame(results)

result.to_csv(
    OUTPUT / "feature_specific_statistics.csv",
    index=False
)

print("\n===== FEATURE-SPECIFIC POPULATION =====")
print(result.to_string(index=False))

print("\nSaved:")
print(OUTPUT / "feature_specific_statistics.csv")

print("\nStatistics calculation completed.")
print("No scaler has been fitted.")
