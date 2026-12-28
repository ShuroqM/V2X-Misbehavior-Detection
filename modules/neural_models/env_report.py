"""Prints the environment record the guide asks for, plus a minimal forward pass.
Run:  python env_report.py | tee env_report.txt"""
import platform
import sys

import numpy
import torch

print("python        :", sys.version.split()[0])
print("machine       :", platform.machine(), "(should be arm64 on an M1)")
print("platform      :", platform.platform())
print("numpy         :", numpy.__version__)
print("torch         :", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("mps available :", torch.backends.mps.is_available())
try:
    import torch_geometric
    print("torch_geometric:", torch_geometric.__version__)
except Exception as exc:  # noqa: BLE001
    print("torch_geometric: NOT importable ->", repr(exc))

x = torch.randn(4, 3)
y = torch.nn.Linear(3, 2)(x)
print("minimal tensor op + forward pass OK, output shape:", tuple(y.shape))
