#!/usr/bin/env python3
"""Run the independent Week 2 role test suites from repository root."""
from __future__ import annotations
import subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
SUITES = [
    "tests/unit",
    "modules/role2/tests",
    "modules/role3/tests",
    "modules/role4/tests",
    "modules/role5/phase2/tests",
    "modules/role6/tests",
]
cmd = [sys.executable, "-m", "pytest", "-q", "--import-mode=importlib", *SUITES]
raise SystemExit(subprocess.call(cmd, cwd=ROOT))
