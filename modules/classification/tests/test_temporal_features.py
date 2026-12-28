import math
import statistics
import numpy as np
import pytest
from feature_names import TEMPORAL_NAMES, GRAPH_STAT_NAMES
from temporal_features import temporal_features, temporal_features_batch


def ramp():
    # channel c at time t = 100*c + (t+1)
    return np.array([[100 * c + t for c in range(34)] for t in range(1, 11)], float)


def test_hand_computed_values():
    out = temporal_features(ramp())
    assert out.shape == (170,)
    for c in range(34):
        # 1..10: mean 5.5, sample variance 82.5/9, min 1, max 10, last 10
        want = [100 * c + 5.5, math.sqrt(82.5 / 9), 100 * c + 1, 100 * c + 10, 100 * c + 10]
        np.testing.assert_allclose(out[c::34], want)


def test_population_std_option():
    out = temporal_features(ramp(), std_ddof=0)
    np.testing.assert_allclose(out[34:68], math.sqrt(8.25))


def test_against_stdlib_on_random_data():
    x = np.random.default_rng(7).normal(size=(10, 34))
    out = temporal_features(x)
    for c in range(34):
        s = x[:, c].tolist()
        np.testing.assert_allclose(
            out[c::34], [statistics.fmean(s), statistics.stdev(s), min(s), max(s), s[-1]])


def test_last_is_final_window_not_max():
    out = temporal_features(ramp()[::-1])
    assert out[136] == 1 and out[102] == 10


def test_constant_sequence_and_names():
    out = temporal_features(np.full((10, 34), 3.0))
    assert (out[34:68] == 0).all()
    assert TEMPORAL_NAMES[0] == "seq_mean__" + GRAPH_STAT_NAMES[0]
    assert TEMPORAL_NAMES[169] == "seq_last__graph_density"


def test_batch_matches_single():
    x = np.random.default_rng(0).normal(size=(3, 10, 34))
    np.testing.assert_allclose(temporal_features_batch(x)[2], temporal_features(x[2]))


@pytest.mark.parametrize("shape", [(9, 34), (11, 34), (34, 10), (10, 33), (340,), (1, 10, 34)])
def test_bad_shape(shape):
    with pytest.raises(ValueError):
        temporal_features(np.zeros(shape))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_invalid_values_rejected(bad):
    x = np.zeros((10, 34)); x[4, 5] = bad
    with pytest.raises(ValueError, match=r"\(0, 4, 5\)|\(4, 5\)"):
        temporal_features(x)


def test_masked_strings_and_ddof_rejected():
    with pytest.raises(ValueError):
        temporal_features(np.ma.masked_equal(ramp(), 1))
    with pytest.raises(TypeError):
        temporal_features(np.full((10, 34), "1"))
    with pytest.raises(ValueError):
        temporal_features(ramp(), std_ddof=2)
