$ErrorActionPreference = "Stop"
python -m pytest -q
Push-Location modules/role4; python -m pytest -q; Pop-Location
Push-Location modules/role6; python -m pytest -q test_shapes.py; Pop-Location
