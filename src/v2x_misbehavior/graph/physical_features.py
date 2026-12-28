"""Raw VeReMi NextGen message -> the 8 physical variables.

position_x/y and distance follow the dataset fields and the authors' README.
speed_x/y and acceleration_x/y are OUR RECONSTRUCTION: the authors' CSV-building
code was not released. We assume heading = degrees clockwise from +y (north),
so x = value*sin(hed), y = value*cos(hed). This matches vehicle displacement on the Validation export (see real_data_check.md).
"""
import math

import numpy as np

try:
    from ..features.feature_names import PHYSICAL_VARIABLES
except ImportError:  # legacy standalone/test import
    from feature_names import PHYSICAL_VARIABLES


def _xy(pos):
    parts = pos.split(",") if isinstance(pos, str) else pos
    if len(parts) != 3:
        raise ValueError(f"pos must have 3 components, got {pos!r}")
    return float(parts[0]), float(parts[1])


def physical_vector(message):
    """One receiver-log observation -> float array in PHYSICAL_VARIABLES order (unscaled)."""
    s, r = message["sender"], message["receiver"]
    (x, y), (rx, ry) = _xy(s["pos"]), _xy(r["pos"])
    spd, acl, hed = float(s["spd"]), float(s["acl"]), float(s["hed"])
    sin, cos = math.sin(math.radians(hed)), math.cos(math.radians(hed))
    out = np.array([x, y, spd * sin, spd * cos, acl * sin, acl * cos, hed,
                    math.hypot(x - rx, y - ry)])
    if len(out) != len(PHYSICAL_VARIABLES) or not np.isfinite(out).all():
        raise ValueError("non-finite physical feature")
    return out


def heading_alignment(positions_xy, headings_deg, min_step=1.0):
    """Median cosine between displacement and assumed heading vector.

    Pass consecutive BENIGN messages of ONE sender in time order. Near +1 supports
    the convention; near 0 or negative contradicts it.
    """
    p = np.asarray(positions_xy, float)
    h = np.radians(np.asarray(headings_deg, float))[:-1]
    d = np.diff(p, axis=0)
    n = np.linalg.norm(d, axis=1)
    keep = n >= min_step
    if not keep.any():
        raise ValueError("no displacement of at least min_step")
    u = np.column_stack([np.sin(h), np.cos(h)])
    return float(np.median((d[keep] * u[keep]).sum(1) / n[keep]))


ROLE2_COLUMNS = ("sender_pos_x", "sender_pos_y", "sender_spd", "sender_acl", "sender_hed",
                 "receiver_pos_x", "receiver_pos_y")


def physical_matrix(table):
    """Data Preparation message table (DataFrame) -> [rows, 8], same order and row order (unscaled)."""
    missing = [c for c in ROLE2_COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    x, y, spd, acl, hed, rx, ry = (table[c].to_numpy(dtype=float) for c in ROLE2_COLUMNS)
    sin, cos = np.sin(np.radians(hed)), np.cos(np.radians(hed))
    out = np.column_stack([x, y, spd * sin, spd * cos, acl * sin, acl * cos, hed,
                           np.hypot(x - rx, y - ry)])
    if not np.isfinite(out).all():
        raise ValueError("non-finite physical feature")
    return out
