import math
import numpy as np
import pytest
from feature_names import PHYSICAL_VARIABLES
from physical_features import physical_vector, heading_alignment
from preprocessing import TrainScaler


def msg(hed):
    return {"sender": {"pos": "10,20,0", "spd": 2.0, "acl": -1.0, "hed": hed},
            "receiver": {"pos": "13,24,0"}}


def test_order_distance_and_east_heading():
    np.testing.assert_allclose(physical_vector(msg(90.0)), [10, 20, 2, 0, -1, 0, 90, 5], atol=1e-12)
    assert PHYSICAL_VARIABLES[-1] == "distance"


def test_north_heading():
    np.testing.assert_allclose(physical_vector(msg(0.0))[2:6], [0, 2, 0, -1], atol=1e-12)


def test_bad_position():
    m = msg(0.0); m["sender"]["pos"] = "1,2"
    with pytest.raises(ValueError):
        physical_vector(m)


def test_heading_alignment():
    east = [[0, 0], [5, 0], [10, 0]]
    assert heading_alignment(east, [90, 90, 90]) == pytest.approx(1)
    assert heading_alignment(east, [0, 0, 0]) == pytest.approx(0, abs=1e-12)


def test_scaler_train_only_sample_std_and_floor():
    sc = TrainScaler(1e-6).fit([[1, 7], [3, 7]], split="train")
    np.testing.assert_allclose(sc.transform([[5, 8]]), [[3 / math.sqrt(2), 1]])
    with pytest.raises(ValueError):
        TrainScaler(1e-6).fit([[1], [2]], split="test")


def test_role2_table_matches_single_message():
    pd = pytest.importorskip("pandas")
    from physical_features import physical_matrix
    t = pd.DataFrame([{"sender_pos_x": 10, "sender_pos_y": 20, "sender_spd": 2.0, "sender_acl": -1.0,
                       "sender_hed": 37.0, "receiver_pos_x": 13, "receiver_pos_y": 24}])
    np.testing.assert_allclose(physical_matrix(t)[0], physical_vector(msg(37.0)))
    with pytest.raises(ValueError):
        physical_matrix(t.drop(columns="sender_hed"))
