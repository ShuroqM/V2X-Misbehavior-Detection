import numpy as np
import pytest
from bagged_trees import BaggedTrees, fuse_features, select_on_validation
from feature_names import MODEL_FEATURE_NAMES as N
from leakage_guard import LeakageError, check_model_matrix


def data(n=80, seed=0, classes=(0, 1, 2, 3)):
    rng = np.random.default_rng(seed)
    y = np.array(classes)[np.arange(n) % len(classes)]
    X = rng.normal(size=(n, 298)); X[:, :20] += 3 * y[:, None]
    return X, y


def small():
    return BaggedTrees(n_estimators=25, n_jobs=1)


def test_default_configuration_builds_800_trees():
    m = BaggedTrees().fit(*data(40), N, split="train")
    assert len(m.model_.estimators_) == 800
    p = m.model_.get_params()
    assert p["bootstrap"] and p["criterion"] == "gini" and p["min_samples_leaf"] == 1 and p["max_features"] == 18
    assert p["class_weight"] == "balanced"


def test_shapes_learning_and_reproducibility():
    X, y = data(); Xv, yv = data(seed=1)
    a = small().fit(X, y, N, split="train")
    b = small().fit(X, y, N, split="train")
    proba = a.predict_proba(Xv, N)
    assert proba.shape == (80, 4)
    np.testing.assert_allclose(proba.sum(1), 1)
    np.testing.assert_allclose(proba, b.predict_proba(Xv, N))
    assert a.evaluate(Xv, yv, N)["accuracy"] > 0.9


def test_two_class_week1_scope():
    m = small().fit(*data(classes=(0, 3)), N, split="train")
    X, y = data(seed=2, classes=(0, 3))
    assert (m.predict_proba(X, N)[:, 1:3] == 0).all()
    assert set(m.predict(X, N)) <= {0, 3}
    assert len(m.evaluate(X, y, N, labels=(0, 3))["f1"]) == 2


@pytest.mark.parametrize("split", ["validation", "test", "all"])
def test_fit_only_on_train(split):
    with pytest.raises(ValueError):
        small().fit(*data(), N, split=split)


def test_fusion():
    out = fuse_features(np.ones((3, 128)), np.zeros((3, 170)))
    assert out.shape == (3, 298) and out[0, 127] == 1 and out[0, 128] == 0
    with pytest.raises(ValueError):
        fuse_features(np.ones((3, 98)), np.zeros((3, 170)))


@pytest.mark.parametrize("bad", ["sender_id", "attacker", "messageID", "message_id",
                                 "sender_alias", "SenderAlias", "sender.id", "seq_last__sender_alias"])
def test_forbidden_columns(bad):
    names = (bad,) + N[1:]
    with pytest.raises(LeakageError, match="forbidden"):
        small().fit(*data(), names, split="train")


def test_guard_on_predict_order_extra_column_and_missing_names():
    m = small().fit(*data(), N, split="train")
    X, _ = data()
    with pytest.raises(LeakageError):
        m.predict(X, ("attacker",) + N[1:])
    with pytest.raises(LeakageError):
        m.predict(X, N[::-1])
    with pytest.raises(LeakageError):
        check_model_matrix(X, None)
    with pytest.raises(LeakageError):
        check_model_matrix(X, ("raw_alias",) + N[1:])
    with pytest.raises(ValueError):
        check_model_matrix(np.hstack([X, X[:, :1]]), N)


def test_dataframe_column_mismatch():
    pd = pytest.importorskip("pandas")
    X, _ = data(4)
    df = pd.DataFrame(X, columns=("sender_id",) + N[1:])
    with pytest.raises(LeakageError):
        check_model_matrix(df, N)


def test_nan_and_unfitted():
    X, y = data(); X[0, 0] = np.nan
    with pytest.raises(ValueError):
        small().fit(X, y, N, split="train")
    with pytest.raises(RuntimeError):
        small().predict(data()[0], N)


def test_validation_selection():
    best, res = select_on_validation(*data(), *data(seed=1), N, leaf_candidates=(1, 20),
                                     max_features_candidates=("sqrt",), n_estimators=15, n_jobs=1)
    assert len(res) == 2
    assert best.params["min_samples_leaf"] == max(res, key=lambda r: r["val_accuracy"])["min_samples_leaf"]
