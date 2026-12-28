"""Regression on the real InTAS highway_2 Data Replay subset. Skipped unless V2X_REAL_DATA is set.

    V2X_REAL_DATA=/path/to/folder-with-Train-Validation-Test python -m pytest -q tests/test_real_subset.py
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = os.environ.get("V2X_REAL_DATA")


@pytest.mark.skipif(not DATA, reason="set V2X_REAL_DATA to run on the real subset")
def test_real_subset_matches_role4_checkpoints(tmp_path):
    subprocess.run(
        [sys.executable, str(ROOT / "run_real_subset.py"), "--data-root", DATA, "--out", str(tmp_path)],
        check=True, capture_output=True, text=True,
    )
    import json
    report = json.loads((tmp_path / "report.json").read_text())
    for convention in ("audit", "floored"):
        checks = report[convention]["checkpoints_vs_role4"]["Validation"]
        assert all(v["match"] for v in checks.values()), (convention, checks)
        assert report[convention]["imputed_values"] == 0
        assert all(report[convention]["sequence_report"]["checks"].values())
