"""[10, 34] graph-statistic sequence -> 170 temporal descriptors.

Order (descriptor blocks, as in the paper's p_i):
    out[0:34] mean, [34:68] std, [68:102] min, [102:136] max, [136:170] last
    index = descriptor_index * 34 + channel_index
Time runs along axis 0, oldest window first.

std_ddof defaults to 1 (sample), as in the authors' std(X,0,2).
Input must be the window statistics AFTER the train-fitted window scaling (preprocessing.py).
Missing/invalid values are rejected, never imputed.
"""
import numpy as np

from feature_names import TEMPORAL_NAMES

N_WINDOWS, N_CHANNELS, N_OUT = 10, 34, 170
DEFAULT_STD_DDOF = 1


def _validate(arr, ndim):
    if np.ma.isMaskedArray(arr) and np.ma.is_masked(arr):
        raise ValueError("masked values are not allowed")
    x = np.asarray(arr)
    if x.dtype.kind not in "fiu":
        raise TypeError(f"expected a real numeric array, got dtype {x.dtype}")
    x = x.astype(np.float64)
    if x.ndim != ndim or x.shape[-2:] != (N_WINDOWS, N_CHANNELS):
        want = "[10, 34]" if ndim == 2 else "[samples, 10, 34]"
        raise ValueError(f"expected shape {want}, got {x.shape}")
    bad = np.argwhere(~np.isfinite(x))
    if len(bad):
        raise ValueError(f"{len(bad)} NaN/inf values; first at index {tuple(bad[0].tolist())}")
    return x


def temporal_features_batch(sequences, std_ddof=DEFAULT_STD_DDOF):
    """[samples, 10, 34] -> [samples, 170]."""
    if std_ddof not in (0, 1):
        raise ValueError("std_ddof must be 0 or 1")
    x = _validate(sequences, 3)
    out = np.concatenate(
        [x.mean(1), x.std(1, ddof=std_ddof), x.min(1), x.max(1), x[:, -1, :]], axis=1
    )
    if not np.isfinite(out).all():
        raise ValueError("descriptor overflow produced non-finite values")
    assert out.shape == (len(x), N_OUT) and len(TEMPORAL_NAMES) == N_OUT
    return out


def temporal_features(sequence, std_ddof=DEFAULT_STD_DDOF):
    """[10, 34] -> [170]."""
    return temporal_features_batch(_validate(sequence, 2)[None], std_ddof)[0]
