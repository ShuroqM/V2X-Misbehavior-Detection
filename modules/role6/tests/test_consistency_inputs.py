import numpy as np, pandas as pd, pytest, torch
from bilstm_authors import SequenceEncoder, SequenceNet
from sequences98 import apply_extra_scaler, assemble, fit_extra_scaler, load_consistency_windows


def test_encoder_accepts_127_and_rejects_wrong_width():
    enc = SequenceEncoder(in_dim=127)
    assert enc(torch.randn(3, 10, 127)).shape == (3, 128)
    with pytest.raises(ValueError):
        enc(torch.randn(3, 10, 98))
    assert SequenceNet(in_dim=127)(torch.randn(2, 10, 127)).shape == (2, 4)


def test_extra_scaler_is_fit_on_train_only_and_logged():
    rng = np.random.default_rng(0)
    extra = np.abs(rng.normal(size=(40, 3))) * 100
    split = np.array(["Train"] * 20 + ["Validation"] * 10 + ["Test"] * 10)
    extra[20:] *= 1000                                              # later splits must not move the fit
    sc = fit_extra_scaler(extra, split)
    t = np.log1p(extra[:20])
    assert np.allclose(sc["mean"], t.mean(0)) and np.allclose(sc["std"], t.std(0, ddof=1)) and sc["fitted_on"] == "Train"
    z = apply_extra_scaler(extra, sc)
    assert np.allclose(z[:20].mean(0), 0, atol=1e-5)


def test_zero_variance_column_is_left_unscaled():
    extra = np.ones((10, 2)); extra[:, 1] = np.arange(10)
    sc = fit_extra_scaler(extra, np.array(["Train"] * 10))
    assert sc["std"][0] == 1.0 and np.isfinite(apply_extra_scaler(extra, sc)).all()


def test_load_consistency_is_strict(tmp_path):
    df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]}, index=pd.Index(["w0", "w1"], name="window_id"))
    p = tmp_path / "c.csv.gz"; df.to_csv(p, compression="gzip")
    arr, cols = load_consistency_windows(p, ["w1", "w0"])
    assert cols == ["a", "b"] and arr[0, 0] == 2.0                  # aligned to the requested graph order
    with pytest.raises(ValueError):
        load_consistency_windows(p, ["w0", "w2"])


def test_assemble_appends_extra_columns_after_the_98():
    n = 12
    emb = np.random.randn(n, 64).astype("float32"); extra = np.random.randn(n, 29).astype("float32")
    ids = [f"g{i}" for i in range(n)]
    seq = pd.DataFrame({"window_ids": [";".join(ids[:10]), ";".join(ids[2:12])], "label_id": [0, 3],
                        "sequence_id": ["s0", "s1"], "split": ["Train", "Train"]})
    st = {"stats": np.random.randn(2, 10, 34).astype("float32")}
    X, *_ = assemble(emb, ids, seq, st, extra)
    assert X.shape == (2, 10, 127) and np.allclose(X[0, 0, 98:], extra[0])
    X98, *_ = assemble(emb, ids, seq, st)
    assert X98.shape == (2, 10, 98) and np.allclose(X98, X[:, :, :98])
