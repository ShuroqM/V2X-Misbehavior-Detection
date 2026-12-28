#!/usr/bin/env python3
"""Run the complete unit/integration test suite."""
from __future__ import annotations
import subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
SUITES = [
    "tests/unit",
    "modules/data_preparation/tests",
    "modules/graph_sequence/tests",
    "modules/classification/tests",
    "modules/neural_models/tests",
]
cmd = [sys.executable, "-m", "pytest", "-q", "--import-mode=importlib", *SUITES]
raise SystemExit(subprocess.call(cmd, cwd=ROOT))
