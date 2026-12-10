#!/usr/bin/env bash
set -e
python -m pytest -q
( cd modules/role4 && python -m pytest -q )
( cd modules/role6 && python -m pytest -q test_shapes.py )
