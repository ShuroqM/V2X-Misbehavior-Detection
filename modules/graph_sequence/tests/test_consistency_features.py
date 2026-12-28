import os, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "vendor_data_preparation", ROOT / "vendor_classification"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import consistency_features as cf

ROLE2 = os.environ.get("V2X_ROLE2_ROOT")


def sender(alias, n=12, speed=15.0, dt=1.0, speed_report_factor=1.0, jump_at=None, run="r", recv="veh_9", start_t=0):
    """One sender moving east at `speed` m/s, reporting speed*speed_report_factor. Physical units."""
    t = start_t + np.arange(n) * dt
    x = 1000.0 + speed * t
    if jump_at is not None:
        x = x.copy()
        x[jump_at:] += 150.0
    return pd.DataFrame(dict(
        split="Train", run=run, receiver_id=recv, sender_alias=alias, messageID=np.arange(n) + alias * 1000,
        sendTime=(t * 1e9).astype("int64"), sender_id=f"veh_{alias}",
        position_x=x, position_y=2000.0, speed_x=speed * speed_report_factor, speed_y=0.0,
        acceleration_x=0.0, acceleration_y=0.0, heading=90.0, distance=50.0))


def test_consistent_sender_has_near_zero_residuals():
    r = cf.message_residuals(sender(1))
    assert r[["pos_res", "acc_res", "jump", "dspeed", "dhead"]].iloc[1:].max().le(15.0 + 1e-6).all()
    assert r["pos_res"].iloc[1:].max() < 1e-6 and r["acc_res"].iloc[1:].max() < 1e-6 and r["dhead"].iloc[1:].max() < 1e-6
    assert r["pos_res"].iloc[0] != r["pos_res"].iloc[0]          # first message has no predecessor -> NaN


def test_speed_offset_breaks_speed_vs_movement():
    r = cf.message_residuals(sender(2, speed=15.0, speed_report_factor=1.5))
    assert r["pos_res"].iloc[1:].min() == pytest.approx(7.5)      # reports 22.5 m/s, moves 15 m/s


def test_replay_style_jump_is_visible():
    r = cf.message_residuals(sender(3, jump_at=6))
    assert r["jump"].max() > 150 and r["pos_res"].max() > 100


def test_pairs_further_apart_than_limit_are_not_compared():
    r = cf.message_residuals(sender(4, dt=2.0))
    assert r[["pos_res", "acc_res", "jump", "dspeed", "dhead"]].isna().all().all()


def test_runs_and_receivers_are_not_mixed():
    a = sender(5, run="r1")
    b = sender(5, run="r2")                                         # same alias and times in another run
    both = pd.concat([a, b], ignore_index=True)
    r = cf.message_residuals(both)
    assert r["pos_res"].iloc[1:].notna().sum() >= 2 * 10            # not NaN from dt==0 pairs across runs


def test_feature_names_and_shapes():
    assert len(cf.window_feature_names()) == 29 and len(cf.sequence_feature_names()) == 87
    assert len(set(cf.sequence_feature_names())) == 87
    assert not any("sender_id" in n or "attacker" in n or "label" in n for n in cf.sequence_feature_names())


def test_window_and_sequence_aggregation():
    msgs = pd.concat([sender(6, n=30), sender(7, n=30, speed_report_factor=1.5)], ignore_index=True)
    msgs["window_index"] = (msgs["sendTime"] // 10**9 // 3).astype(int)           # 3 s windows -> 10 windows
    msgs["window_id"] = "Train/r/audit/" + msgs["window_index"].astype(str)
    res = cf.message_residuals(msgs)
    dist = msgs[cf.KEY].copy(); dist["dist_res"] = 0.05
    wf = cf.window_features(msgs, res, dist)
    assert list(wf.columns) == cf.window_feature_names() and len(wf) == 10
    assert wf["pos_res_smax"].iloc[3] == pytest.approx(7.5)         # worst sender dominates the max, not diluted by the benign one
    assert wf["pos_res_smed"].iloc[3] == pytest.approx(3.75)        # median over {0, 7.5}
    assert wf["dres_far"].eq(0).all() and np.isfinite(wf.to_numpy()).all()
    table = pd.DataFrame({"window_ids": [tuple(wf.index)]})
    sf = cf.sequence_features(wf, table)
    assert sf.shape == (1, 87)
    n = len(wf.columns)
    assert sf[0, :n] == pytest.approx(wf.mean().to_numpy(), rel=1e-5)               # mean block
    assert sf[0, n:2 * n] == pytest.approx(wf.max().to_numpy(), rel=1e-5)           # max block
    assert sf[0, 2 * n:] == pytest.approx(wf.iloc[-1].to_numpy(), rel=1e-5)         # last block


def test_distance_residual_flags_a_replayed_position():
    s = sender(8, n=6)
    own = pd.DataFrame(dict(split="Train", receiver_id="veh_9", t=s["sendTime"], rx=s["position_x"] + 50.0, ry=2000.0))
    s = s.copy(); s["distance"] = 50.0
    s.loc[s.index[3:], "position_x"] += 200.0                         # position replayed, reported distance unchanged
    d = cf.distance_residual(s, own).sort_values("messageID")
    assert d["dist_res"].iloc[:3].max() < 1e-6 and d["dist_res"].iloc[3:].min() > 99.9    # receiver was 50 m away, replayed position is 150 m away


def test_scaler_feature_order_is_checked(tmp_path):
    bad = tmp_path / "s.npz"
    np.savez(bad, features=np.array(list(reversed(cf.PHYSICAL))), mean=np.zeros(8), std=np.ones(8))
    with pytest.raises(ValueError):
        cf.load_scaler(bad)


@pytest.mark.skipif(not ROLE2, reason="set V2X_ROLE2_ROOT to the Data Preparation folder to run on the real data")
def test_pipeline_writes_consistency_files_for_every_kept_sequence(tmp_path):
    role2 = Path(ROLE2)
    subprocess.run([sys.executable, str(ROOT / "run_approved_pipeline.py"), "--standardized-dir", str(role2 / "standardized"),
                    "--role2-root", str(role2), "--out", str(tmp_path)], check=True, capture_output=True)
    for conv, n in (("audit", 42624), ("floored", 42208)):
        z = np.load(tmp_path / conv / "sequence_consistency_87.npz", allow_pickle=True)
        ids = np.load(tmp_path / conv / "sequence_stats_34.npz", allow_pickle=True)["sequence_id"]
        assert z["features"].shape == (n, 87) and np.array_equal(z["sequence_id"], ids) and np.isfinite(z["features"]).all()
