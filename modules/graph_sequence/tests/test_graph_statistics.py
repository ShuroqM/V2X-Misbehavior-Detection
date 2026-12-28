import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from contracts import N_STATS, PHYSICAL_VARIABLES, TRAIN
from feature_names import GRAPH_STAT_NAMES
from feature_names import PHYSICAL_VARIABLES as ROLE4_VARIABLES
from graph_statistics import STAT_NAMES, StatScaler, compute_graph_statistics, fit_stat_scaler

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "graph_stats_fixture.json").read_text())


def test_names_and_order_match_role4():
    assert PHYSICAL_VARIABLES == ROLE4_VARIABLES
    assert STAT_NAMES == GRAPH_STAT_NAMES
    assert len(STAT_NAMES) == N_STATS == 34


def test_matches_authors_fixture_v2():
    Z = np.array(FIXTURE["message_rows_M_by_8"], dtype=float)
    edges = FIXTURE["directed_edges_without_self_loops"]
    got = compute_graph_statistics(Z, n_nodes=FIXTURE["n_nodes"], n_non_self_edges=len(edges))
    np.testing.assert_allclose(got, FIXTURE["expected_34"], rtol=0, atol=1e-12)


def test_statistics_run_over_message_rows_not_nodes():
    # One sender, two messages with different values: 2 nodes, but the variable statistics see both rows.
    Z = np.array([[1.0] * 8, [3.0] * 8])
    s = compute_graph_statistics(Z, n_nodes=2, n_non_self_edges=1)
    np.testing.assert_allclose(s[0:8], 2.0)              # mean
    np.testing.assert_allclose(s[8:16], np.sqrt(2.0))        # MATLAB std(X,0): sample std of [1, 3]
    np.testing.assert_allclose(s[16:24], 1.0)            # min
    np.testing.assert_allclose(s[24:32], 3.0)            # max
    assert s[32] == pytest.approx(np.log(3.0))           # ln(1 + M), M = 2
    assert s[33] == pytest.approx(0.5)                   # 1 / (2 * 1)


def test_single_message_has_zero_std():
    s = compute_graph_statistics(np.arange(8.0)[None, :], n_nodes=2, n_non_self_edges=1)
    np.testing.assert_array_equal(s[8:16], 0.0)
    assert s[32] == pytest.approx(np.log(2.0))


def test_density_counts_directed_non_self_edges_only():
    Z = np.ones((4, 8))
    assert compute_graph_statistics(Z, 3, 6)[33] == 1.0   # complete digraph on 3 nodes
    assert compute_graph_statistics(Z, 3, 0)[33] == 0.0
    assert compute_graph_statistics(Z, 1, 0)[33] == 0.0   # N(N-1) = 0 uses denominator 1


@pytest.mark.parametrize("Z, n, e", [
    (np.ones((2, 7)), 2, 1),          # wrong width
    (np.ones((0, 8)), 2, 1),          # no messages
    (np.full((2, 8), np.nan), 2, 1),  # non-finite
    (np.ones((2, 8)), 2, 3),          # more edges than N(N-1)
    (np.ones((2, 8)), -1, 0),         # negative nodes
])
def test_rejects_bad_inputs(Z, n, e):
    with pytest.raises(ValueError):
        compute_graph_statistics(Z, n, e)


def test_second_stage_scaler_is_train_valid_only_and_floors_constant_columns():
    index = pd.DataFrame({
        "split": [TRAIN, TRAIN, TRAIN, "Validation"],
        "valid": [True, True, False, True],
    })
    base = np.tile(np.arange(34, dtype=float), (4, 1))
    base[1] += 2.0
    base[0, 0] = 5.0
    base[1, 0] = 5.0          # column 0 is constant among Train valid graphs
    base[2] = 1000.0          # Train but invalid: must be ignored
    base[3] = 1e6             # Validation: must be ignored
    sc = fit_stat_scaler(index, base)
    np.testing.assert_allclose(sc.mean_[1:], np.arange(1, 34) + 1.0)
    np.testing.assert_allclose(sc.scale_[1:], np.sqrt(2.0))
    assert sc.mean_[0] == 5.0 and sc.scale_[0] == 1.0          # floor: divisor 1
    out = sc.transform(np.vstack([base[0], np.full(34, np.nan)]))
    assert np.isnan(out[1]).all() and np.isfinite(out[0]).all()


def test_stat_scaler_needs_two_finite_rows():
    with pytest.raises(ValueError):
        StatScaler.fit(np.ones((1, 34)))
    with pytest.raises(ValueError):
        StatScaler.fit(np.vstack([np.ones(34), np.full(34, np.nan)]))
