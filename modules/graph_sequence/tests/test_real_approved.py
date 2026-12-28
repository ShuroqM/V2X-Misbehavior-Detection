"""Regression on Data Preparation's real four-scenario data. Skipped unless both variables are set:

    V2X_ROLE2_ROOT=/path/to/role-2 python -m pytest -q tests/test_real_approved.py

The expected counts are the ones recorded in handoff/report.json (Data Preparation window tables agree with them).
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ROLE2 = os.environ.get("V2X_ROLE2_ROOT")

EXPECTED = {
    "audit": {"windows": 50400, "valid": 50400, "sequences": 42624, "excluded": 0},
    "floored": {"windows": 50076, "valid": 50076, "sequences": 42208, "excluded": 0},
}


@pytest.mark.skipif(not ROLE2, reason="set V2X_ROLE2_ROOT to the Data Preparation folder to run on the real data")
def test_real_run_matches_recorded_counts(tmp_path):
    role2 = Path(ROLE2)
    subprocess.run(
        [sys.executable, str(ROOT / "run_approved_pipeline.py"),
         "--standardized-dir", str(role2 / "standardized"), "--role2-root", str(role2),
         "--out", str(tmp_path)],
        check=True, capture_output=True, text=True,
    )
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["inputs"]["circular_variant_used"] is False
    for convention, want in EXPECTED.items():
        section = report["conventions"][convention]
        assert section["windows"] == want["windows"]
        assert section["valid_windows"] == want["valid"]
        assert section["role2_agreement"]["valid_flag_mismatches"] == 0
        assert section["role2_agreement"]["label_mismatches_on_windows_valid_in_both"] == 0
        assert section["role2_window_cross_check"]["valid_flag_mismatches"] == 0
        assert section["sequence_report"]["kept"] == want["sequences"]
        assert section["sequence_report"]["excluded_multiple_attack_types"] == want["excluded"]
        assert all(section["sequence_report"]["checks"].values())
        assert section["imputed_values"] == 0
