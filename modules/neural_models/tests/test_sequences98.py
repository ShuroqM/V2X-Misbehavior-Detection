import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, pytest
from sequences98 import fit_embedding_scaler, apply_embedding_scaler, check_alignment, assemble


def toy(n_graphs=14):
    ids = [f"Train/r/audit/{i}" for i in range(n_graphs)]
    gi = pd.DataFrame({"graph_id": ids})
    seq = pd.DataFrame({"sequence_id": [f"seq|{ids[0]}", f"seq|{ids[2]}"], "split": ["Train", "Train"], "label_id": [0, 3],
                        "window_ids": [";".join(ids[0:10]), ";".join(ids[2:12])]})
    st = {"sequence_id": seq["sequence_id"].to_numpy(), "stats": np.random.default_rng(0).standard_normal((2, 10, 34)).astype(np.float32)}
    return ids, gi, seq, st


def test_scaler_uses_only_train_rows():
    rng = np.random.default_rng(0); emb = rng.standard_normal((40, 64)) + 5
    split = np.array(["Train"] * 20 + ["Validation"] * 10 + ["Test"] * 10)
    emb[20:] += 100                                   # Validation/Test shifted: must not change the fit
    sc = fit_embedding_scaler(emb, split)
    assert np.allclose(sc["mean"], emb[:20].mean(0)) and np.allclose(sc["std"], emb[:20].std(0, ddof=0))
    z = apply_embedding_scaler(emb, sc)
    assert abs(z[:20].mean()) < 1e-5 and z[20:].mean() > 10      # same parameters applied unchanged


def test_constant_column_gets_scale_one():
    emb = np.random.default_rng(1).standard_normal((30, 64)); emb[:, 3] = 7.0
    sc = fit_embedding_scaler(emb, np.array(["Train"] * 30)); assert sc["std"][3] == 1.0


def test_assemble_shape_and_order():
    ids, gi, seq, st = toy(); emb = np.random.default_rng(2).standard_normal((14, 64)).astype(np.float32)
    check_alignment(ids, gi, seq, st)
    X, y, sid, sp = assemble(emb, ids, seq, st)
    assert X.shape == (2, 10, 98) and list(y) == [0, 3]
    assert np.allclose(X[1, 0, :64], emb[2]) and np.allclose(X[1, 0, 64:], st["stats"][1, 0])


@pytest.mark.parametrize("bad", ["missing", "duplicate", "reordered", "extra"])
def test_alignment_rejects_bad_graph_ids(bad):
    ids, gi, seq, st = toy()
    if bad == "missing": ids = ids[:-1]
    if bad == "duplicate": ids = ids[:-1] + [ids[0]]
    if bad == "reordered": ids = [ids[1], ids[0]] + ids[2:]
    if bad == "extra": ids = ids + ["Train/r/audit/99"]
    with pytest.raises(ValueError):
        check_alignment(ids, gi, seq, st)


def test_alignment_rejects_sequence_mismatch():
    ids, gi, seq, st = toy(); st["sequence_id"] = st["sequence_id"][::-1]
    with pytest.raises(ValueError):
        check_alignment(ids, gi, seq, st)
