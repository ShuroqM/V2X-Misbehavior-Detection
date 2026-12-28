
from pathlib import Path
import pandas as pd

from development_loader import load_config, OUTPUT


ROOT = Path(__file__).resolve().parents[2]


def main():

    config = load_config()

    assert config["test_enabled"] is False

    files = [
        path for path in ROOT.rglob("*.csv")
        if "phase2" not in path.relative_to(ROOT).parts
        and any(
            word in path.name.lower()
            for word in ["match", "evidence", "sample"]
        )
    ]

    print("===== WEEK 1 PILOT FILES =====")

    for path in files:

        columns = pd.read_csv(path, nrows=0).columns.tolist()

        print("\nFile:", path.relative_to(ROOT))
        print("Columns:", columns)

    print("\n===== DEVELOPMENT BASELINES =====")

    comparison = pd.read_csv(
        OUTPUT / "development_comparative_evaluation.csv"
    )

    print(comparison.to_string(index=False))

    print("\n===== FINAL CHECK =====")
    print("Test enabled:", config["test_enabled"])
    print("Configuration frozen:", config["configuration_frozen"])
    print("Windowing approved:", config["windowing_approved"])


if __name__ == "__main__":
    main()
