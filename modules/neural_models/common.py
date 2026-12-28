import hashlib, json, platform, sys, time
from pathlib import Path
import numpy as np
import torch

PRESETS = {
    # Authors' released MATLAB (1Experiments.m, standaloneConfig): GAT lr 1e-3, 8 epochs, one graph per update.
    "code": dict(lr=1e-3, epochs=8, batch_size=1),
    # Values read from the paper's hyperparameter table earlier (lr 0.005, 25 epochs). UNVERIFIED against the table.
    "paper": dict(lr=5e-3, epochs=25, batch_size=1),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def env_record(device):
    return dict(python=sys.version.split()[0], platform=platform.platform(), machine=platform.machine(),
                torch=torch.__version__, numpy=np.__version__, device=str(device),
                threads=torch.get_num_threads(), time=time.strftime("%Y-%m-%d %H:%M:%S"))


def write_manifest(npz_path, n_key, n):
    p = Path(npz_path)
    m = {"file": p.name, "sha256": sha256(p), n_key: int(n)}
    (p.with_suffix(".manifest.json")).write_text(json.dumps(m, indent=2))
    return m
