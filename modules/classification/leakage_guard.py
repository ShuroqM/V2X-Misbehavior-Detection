"""Rejects identifiers/labels in model feature matrices.

Two layers: a forbidden-name check, then an exact allow-list of the 298 names.
Limit: both inspect names. They cannot detect an ID hidden under an allowed name.
"""
import re

import numpy as np

from feature_names import MODEL_FEATURE_NAMES

FORBIDDEN = ("senderid", "senderalias", "attacker", "messageid", "receiverid", "label")


class LeakageError(ValueError):
    pass


def forbidden_names(names):
    hits = []
    for name in names:
        key = re.sub(r"[^a-z0-9]", "", str(name).lower())
        if any(f in key for f in FORBIDDEN):
            hits.append(name)
    return hits


def check_model_matrix(X, feature_names, expected_names=MODEL_FEATURE_NAMES):
    """Return X as float64 if names and shape pass, else raise."""
    if feature_names is None:
        raise LeakageError("feature_names is required")
    names = tuple(feature_names)
    hits = forbidden_names(names)
    if hits:
        raise LeakageError(f"forbidden columns in model matrix: {hits}")
    if names != tuple(expected_names):
        extra = sorted(set(names) - set(expected_names))
        raise LeakageError(
            f"feature names/order differ from the contract (n={len(names)}, unexpected={extra[:5]})"
        )
    if hasattr(X, "columns") and tuple(X.columns) != names:
        raise LeakageError("DataFrame columns do not match the declared feature_names")
    arr = np.asarray(X)
    if arr.dtype.kind not in "fiu":
        raise LeakageError(f"model matrix must be numeric, got dtype {arr.dtype}")
    if arr.ndim != 2 or arr.shape[1] != len(names) or arr.shape[0] == 0:
        raise ValueError(f"expected [samples, {len(names)}], got {arr.shape}")
    arr = arr.astype(np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("model matrix contains NaN/inf")
    return arr
