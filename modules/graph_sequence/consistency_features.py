"""Per-sender consistency features (additive Graph Construction extension).

Why: the 34 graph statistics describe each window as a bag of single messages. A constant speed offset and a data
replay are only visible when one sender is followed over time (does the reported speed match how far it moved?
does the position jump?). These features add that view WITHOUT changing any existing Graph Construction output.

Inputs are the approved standardized messages (Data Preparation) and the approved scaler; nothing is fitted here, so there is
no train/validation leakage. The sender key used for following a sender is sender_alias inside one
(split, run, receiver); sender_id is never a feature. Test messages are processed the same way as Train/Validation.

Window features (29), in order:
  for each of pos_res, acc_res, jump, dspeed, dhead:  <name>_mean, <name>_max, <name>_p90      (15, over messages)
  for each of those five:                             <name>_smax, <name>_smed                   (10, over senders)
  valid_frac                                                                                    (1)
  dres_mean, dres_max, dres_far                                                                 (3, distance check)
Sequence features (87): mean, max and last over the 10 windows of each of the 29 window features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PHYSICAL = ("position_x", "position_y", "speed_x", "speed_y", "acceleration_x", "acceleration_y", "heading", "distance")
RESIDUALS = ("pos_res", "acc_res", "jump", "dspeed", "dhead")
MAX_PAIR_GAP_S = 1.5            # consecutive messages further apart than this are not compared
FAR_DISTANCE_M = 1.0            # "far" threshold for the distance check
RECEIVER_TOLERANCE_NS = 600_000_000
GROUP = ["split", "run", "receiver_id", "sender_alias"]
KEY = ["split", "run", "receiver_id", "sender_alias", "messageID"]


def window_feature_names():
    names = [f"{c}_{a}" for c in RESIDUALS for a in ("mean", "max", "p90")]
    names += [f"{c}_{a}" for c in RESIDUALS for a in ("smax", "smed")]
    names += ["valid_frac", "dres_mean", "dres_max", "dres_far"]
    return names


def sequence_feature_names():
    return [f"{a}__{n}" for a in ("mean", "max", "last") for n in window_feature_names()]


def load_scaler(scaler_npz):
    z = np.load(scaler_npz, allow_pickle=True)
    feats = [str(f) for f in z["features"]]
    if tuple(feats) != PHYSICAL:
        raise ValueError(f"scaler feature order {feats} differs from {PHYSICAL}")
    return np.asarray(z["mean"], float), np.asarray(z["std"], float)


def to_physical_units(messages, mean, std):
    """De-standardize with the approved scaler -> metres, m/s, m/s^2, degrees."""
    out = messages[list(KEY) + ["sendTime", "sender_id"]].copy()
    for i, f in enumerate(PHYSICAL):
        out[f] = messages[f].to_numpy(float) * std[i] + mean[i]
    return out


def message_residuals(phys):
    """Consistency residuals per message from the previous message of the same sender (same run and receiver)."""
    p = phys.sort_values(GROUP + ["sendTime"], kind="stable").reset_index(drop=True)
    g = p.groupby(GROUP, sort=False)
    dt = g["sendTime"].diff() / 1e9
    ok = (dt > 0) & (dt < MAX_PAIR_GAP_S)
    d = lambda c: g[c].diff()
    vx = 0.5 * (p["speed_x"] + g["speed_x"].shift())
    vy = 0.5 * (p["speed_y"] + g["speed_y"].shift())
    res = pd.DataFrame({
        "pos_res": np.hypot(d("position_x") / dt - vx, d("position_y") / dt - vy),      # implied vs reported velocity
        "acc_res": np.hypot(d("speed_x") / dt - p["acceleration_x"], d("speed_y") / dt - p["acceleration_y"]),
        "jump": np.hypot(d("position_x"), d("position_y")),
        "dspeed": np.hypot(d("speed_x"), d("speed_y")),
        "dhead": np.abs((d("heading") + 180.0) % 360.0 - 180.0),
    })
    res[~ok.to_numpy()] = np.nan
    return pd.concat([p[KEY], res], axis=1)


def distance_residual(phys, receiver_positions):
    """|distance from reported positions - reported distance|, in metres.

    receiver_positions: DataFrame [split, receiver_id, t, rx, ry] with the receiver's own position (use the raw
    receiver logs when available). Default stand-in: the receiver's own broadcasts in the attack-free 'Normal' run of the same
    split (attacks are added onto that baseline, so its trajectory is the true one). sender_id is used here only to
    look up where the receiving vehicle was; it is not a model feature.
    """
    p = phys.copy()
    p["t"] = p["sendTime"]
    rp = receiver_positions.sort_values("t")
    out = []
    for split, v in p.groupby("split"):
        r = rp[rp["split"] == split]
        mm = pd.merge_asof(v.sort_values("t"), r[["receiver_id", "t", "rx", "ry"]], on="t", by="receiver_id",
                           direction="nearest", tolerance=RECEIVER_TOLERANCE_NS)
        out.append(mm)
    mm = pd.concat(out)
    mm["dist_res"] = np.abs(np.hypot(mm["position_x"] - mm["rx"], mm["position_y"] - mm["ry"]) - mm["distance"])
    return mm[KEY + ["dist_res"]]


def receiver_positions_from_normal(phys, normal_mask):
    """Receiver's own trajectory = its own broadcasts in the Normal run of each split."""
    base = phys[normal_mask].drop_duplicates(["split", "sender_id", "sendTime"])
    return base[["split", "sender_id", "sendTime", "position_x", "position_y"]].rename(
        columns={"sender_id": "receiver_id", "sendTime": "t", "position_x": "rx", "position_y": "ry"})


def window_features(obs, residuals, dist):
    """Aggregate message residuals into one row per window_id (29 features, order = window_feature_names())."""
    x = obs[KEY + ["window_id"]].merge(residuals, on=KEY, how="left").merge(dist, on=KEY, how="left")
    if len(x) != len(obs):
        raise ValueError("merge changed the number of observations (duplicate keys?)")
    x["valid"] = x["pos_res"].notna()
    x["far"] = np.where(x["dist_res"].isna(), np.nan, (x["dist_res"] > FAR_DISTANCE_M).astype(float))
    g = x.groupby("window_id")
    parts = []
    for c in RESIDUALS:
        parts += [g[c].mean().rename(f"{c}_mean"), g[c].max().rename(f"{c}_max"), g[c].quantile(0.9).rename(f"{c}_p90")]
    sg = x.groupby(["window_id", "sender_alias"])[list(RESIDUALS)].mean().groupby("window_id")
    for c in RESIDUALS:
        parts += [sg[c].max().rename(f"{c}_smax"), sg[c].median().rename(f"{c}_smed")]
    parts += [g["valid"].mean().rename("valid_frac"), g["dist_res"].mean().rename("dres_mean"),
              g["dist_res"].max().rename("dres_max"), g["far"].mean().rename("dres_far")]
    out = pd.concat(parts, axis=1).fillna(0.0)
    return out[window_feature_names()]


def sequence_features(win_feats, sequence_table):
    """(n_sequences, 87): mean, max, last over each sequence's 10 windows. Same row order as sequence_table."""
    pos = {w: i for i, w in enumerate(win_feats.index)}
    A = win_feats.to_numpy("float32")
    ids = np.array([[pos[w] for w in ws] for ws in sequence_table["window_ids"]])
    S = A[ids]
    return np.concatenate([S.mean(1), S.max(1), S[:, -1, :]], axis=1)


def build_consistency(messages, obs, sequences_table, scaler_npz, receiver_positions=None):
    """Full chain for one window convention. messages/obs come from the approved Graph Construction pipeline (standardized units)."""
    mean, std = load_scaler(scaler_npz)
    phys = to_physical_units(messages, mean, std)
    res = message_residuals(phys)
    if receiver_positions is None:
        receiver_positions = receiver_positions_from_normal(phys, (messages["scenario"] == "Normal").to_numpy())
    dist = distance_residual(phys, receiver_positions)
    wf = window_features(obs, res, dist)
    return wf, sequence_features(wf, sequences_table)
