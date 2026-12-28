import csv
import json
import os

import numpy as np
import pytest

import develop
import final_test
from alignment import AlignmentError, check_ids, check_disjoint
from bagged_trees import BaggedTrees
from feature_names import TEMPORAL_NAMES
from physical_branch import SequenceIndex, GraphStats, build_sequences, physical_170
from pipeline import sha256_file, sha256_json
from synthetic_data import make_all


# ---------- ID checks ----------
@pytest.mark.parametrize("got,word", [
    (["a", "b"], "missing"), (["a", "b", "c", "d"], "extra"),
    (["a", "b", "b"], "duplicate"), (["a", "c", "b"], "order")])
def test_check_ids_failures(got, word):
    with pytest.raises(AlignmentError, match=word):
        check_ids(["a", "b", "c"], got)


def test_check_ids_ok_and_disjoint():
    check_ids(["a", "b"], ["a", "b"])
    check_disjoint({"train": ["a"], "val": ["b"]})
    with pytest.raises(AlignmentError):
        check_disjoint({"train": ["a", "b"], "val": ["b"]})


# ---------- branch ----------
@pytest.fixture
def cfg(tmp_path):
    return make_all(str(tmp_path))


def test_physical_170_shape_and_order(cfg):
    idx = SequenceIndex.from_csv(cfg["files"]["train"]["index"], "train")
    st = GraphStats.from_csv(cfg["files"]["train"]["stats"])
    seq = build_sequences(idx, st)
    assert seq.shape == (60, 10, 34)
    f = physical_170(idx, st)
    assert f.shape == (60, 170)
    np.testing.assert_allclose(f[:, 136:], seq[:, -1, :])      # "last" block = 10th window
    np.testing.assert_allclose(f[:, :34], seq.mean(1))


def test_missing_graph_stats_is_rejected(cfg, tmp_path):
    p = cfg["files"]["train"]["stats"]
    rows = list(csv.reader(open(p)))
    del rows[5]
    csv.writer(open(p, "w", newline="")).writerows(rows)
    idx = SequenceIndex.from_csv(cfg["files"]["train"]["index"], "train")
    with pytest.raises(AlignmentError, match="no statistics"):
        build_sequences(idx, GraphStats.from_csv(p))


def test_wrong_split_in_index_is_rejected(cfg):
    with pytest.raises(AlignmentError):
        SequenceIndex.from_csv(cfg["files"]["train"]["index"], "test")


def test_reordered_embeddings_rejected(cfg):
    p = cfg["files"]["validation"]["embeddings"]
    z = np.load(p)
    ids, emb = z["sequence_ids"], z["embeddings"]
    np.savez(p, sequence_ids=ids[::-1], embeddings=emb[::-1])
    with pytest.raises(AlignmentError, match="order"):
        develop.develop(cfg)


def test_physical_only_model_uses_170_names():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(40, 170)), np.arange(40) % 4
    m = BaggedTrees(n_estimators=10, n_jobs=1, expected_names=TEMPORAL_NAMES)
    m.fit(X, y, TEMPORAL_NAMES, split="train")
    assert m.predict(X, TEMPORAL_NAMES).shape == (40,)


# ---------- develop + final ----------
def approve(monkeypatch, tmp_path, status="approved", by="Team Leader"):
    c = json.load(open(final_test.CONTRACT_FILE))
    c.update(status=status, approved_by=by)
    p = tmp_path / "contract.json"
    p.write_text(json.dumps(c))
    monkeypatch.setattr(final_test, "CONTRACT_FILE", str(p))
    monkeypatch.setattr(develop, "CONTRACT_FILE", str(p))


def test_develop_never_reads_test(cfg):
    for k in cfg["files"]["test"].values():
        os.remove(k)
    frozen = develop.develop(cfg)
    assert set(frozen["models"]) == {"physical_only", "fused"}
    assert frozen["descriptor_status_at_freeze"] == "fixed_from_matlab_reference"


def test_full_run_and_second_run_refused(cfg, monkeypatch, tmp_path):
    approve(monkeypatch, tmp_path)
    frozen = develop.develop(cfg)
    out = str(tmp_path / "out")
    res = final_test.run(cfg, frozen, out)
    assert set(res["team_results"]) == {"physical_only", "fused"}
    assert res["n_test_sequences"] == 30
    assert os.path.exists(os.path.join(out, "final_test_report.md"))
    assert "completed" in open(os.path.join(out, "final_test.lock")).read()
    with pytest.raises(final_test.NotReady, match="already"):
        final_test.run(cfg, frozen, out)


def test_accepts_source_defined_descriptor_contract_without_personal_approval(cfg):
    frozen = develop.develop(cfg)
    assert final_test.preflight(cfg, frozen) is not None


def test_refuses_edited_frozen_config(cfg, monkeypatch, tmp_path):
    approve(monkeypatch, tmp_path)
    frozen = develop.develop(cfg)
    frozen["models"]["fused"]["min_samples_leaf"] = 99
    with pytest.raises(final_test.NotReady, match="edited"):
        final_test.preflight(cfg, frozen)


def test_refuses_changed_train_file(cfg, monkeypatch, tmp_path):
    approve(monkeypatch, tmp_path)
    frozen = develop.develop(cfg)
    with open(cfg["files"]["train"]["stats"], "a") as f:
        f.write("\n")
    with pytest.raises(final_test.NotReady, match="changed after the freeze"):
        final_test.preflight(cfg, frozen)


def test_refuses_embeddings_not_matching_handoff(cfg, monkeypatch, tmp_path):
    approve(monkeypatch, tmp_path)
    frozen = develop.develop(cfg)
    p = cfg["files"]["test"]["embeddings"]
    z = np.load(p)
    np.savez(p, sequence_ids=z["sequence_ids"], embeddings=z["embeddings"] + 1)
    with pytest.raises(final_test.NotReady, match="handoff checksum"):
        final_test.preflight(cfg, frozen)


def test_id_failure_does_not_burn_the_lock(cfg, monkeypatch, tmp_path):
    approve(monkeypatch, tmp_path)
    frozen = develop.develop(cfg)
    p = cfg["files"]["test"]["embeddings"]
    z = np.load(p)
    np.savez(p, sequence_ids=z["sequence_ids"][::-1], embeddings=z["embeddings"][::-1])
    json.dump({"file": "x", "sha256": sha256_file(p), "n_sequences": 30}, open(cfg["test_handoff_manifest"], "w"))
    out = str(tmp_path / "out")
    with pytest.raises(AlignmentError):
        final_test.run(cfg, frozen, out)
    assert not os.path.exists(os.path.join(out, "final_test.lock"))


def test_stats_scaling_train_fit_runs(cfg, monkeypatch, tmp_path):
    approve(monkeypatch, tmp_path)
    cfg["stats_scaling"] = "train_fit"
    frozen = develop.develop(cfg)
    assert frozen["stats_scaling"] == "train_fit"
    final_test.run(cfg, frozen, str(tmp_path / "o"))


def test_alignment_report_pass_and_fail(cfg):
    import alignment_report as ar
    text, ok = ar.to_md(*ar.verify(cfg, ["train", "validation", "test"]))
    assert ok and "Overall: PASS" in text
    p = cfg["files"]["validation"]["embeddings"]
    z = np.load(p)
    np.savez(p, sequence_ids=z["sequence_ids"][:-1], embeddings=z["embeddings"][:-1])
    text, ok = ar.to_md(*ar.verify(cfg, ["train", "validation"]))
    assert not ok and "missing" in text


# ---------- Moaz's real layout ----------
@pytest.fixture
def cfg3(tmp_path):
    from synthetic_data import make_all_role3
    return make_all_role3(str(tmp_path))


def test_role3_layout_loads_and_matches_descriptors(cfg3):
    from physical_branch import load_role3
    from temporal_features import temporal_features_batch
    idx, seq = load_role3(cfg3["files"]["validation"]["sequences"], cfg3["files"]["validation"]["sequence_stats"], "validation")
    assert len(idx.sequence_ids) == 30 and seq.shape == (30, 10, 34)
    assert idx.sequence_ids[0].startswith("Validation|")
    assert temporal_features_batch(seq).shape == (30, 170)


def test_role3_full_run(cfg3, monkeypatch, tmp_path):
    approve(monkeypatch, tmp_path)
    frozen = develop.develop(cfg3)
    res = final_test.run(cfg3, frozen, str(tmp_path / "out3"))
    assert res["n_test_sequences"] == 30 and res["stats_scaling"] == "as_delivered_by_role3"


def test_role3_refuses_double_scaling(cfg3):
    cfg3["stats_scaling"] = "train_fit"
    with pytest.raises(ValueError, match="already carry"):
        develop.develop(cfg3)


def test_role3_rows_not_aligned_with_stats_rejected(cfg3):
    p = cfg3["files"]["train"]["sequence_stats"]
    z = np.load(p)["stats"]
    np.savez(p, stats=z[:-1])
    with pytest.raises(AlignmentError, match="row-aligned"):
        develop.develop(cfg3)


def test_role3_alignment_report(cfg3):
    import alignment_report as ar
    text, ok = ar.to_md(*ar.verify(cfg3, ["train", "validation", "test"]))
    assert ok
