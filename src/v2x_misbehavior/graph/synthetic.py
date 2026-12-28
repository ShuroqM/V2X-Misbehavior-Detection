"""Synthetic messages in the Data Preparation normalized shape, for tests and the example.

This is NOT VeReMi data. The generator only produces rows with the same columns, so the pipeline
can be exercised end to end. Windowing uses Data Preparation's vendored create_windows (audit mode) unchanged.
"""

import numpy as np
import pandas as pd

try:
    from ..data.windowing import create_windows  # shared Data Preparation implementation
except ImportError:  # legacy standalone/test import
    import sys
    from pathlib import Path
    ROOT = Path(__file__).resolve().parent
    DATA_DIR = ROOT.parent / "data"
    if str(DATA_DIR) not in sys.path:
        sys.path.insert(0, str(DATA_DIR))
    from windowing import create_windows

WINDOW_NS = 1_000_000_000


def row(split="Train", run="run_a", receiver=1, sender=2, t_rcv=0, t_send=None, attacker=0,
        attack_type=None, pos=(0.0, 0.0), spd=0.0, acl=0.0, hed=0.0, recv_pos=(0.0, 0.0),
        alias=None, message_id=0):
    """One receiver-log observation. source_row is assigned later by to_frame()."""
    t_send = t_rcv if t_send is None else t_send
    if attack_type is None:
        attack_type = "data_replay" if attacker else "normal"
    return {
        "split": split,
        "run": run,
        "receiver_file": f"{split}/{run}/{receiver}.json",
        "receiver_id": str(receiver),
        "sender_id": sender,
        "sender_alias": sender if alias is None else alias,
        "messageID": message_id,
        "attacker": int(attacker),
        "attack_type": attack_type,
        "sendTime": int(t_send),
        "rcvTime": int(t_rcv),
        "sender_pos_x": float(pos[0]),
        "sender_pos_y": float(pos[1]),
        "sender_spd": float(spd),
        "sender_acl": float(acl),
        "sender_hed": float(hed),
        "receiver_pos_x": float(recv_pos[0]),
        "receiver_pos_y": float(recv_pos[1]),
    }


def to_frame(rows, drop_attack_type=False):
    """Rows -> normalized table. source_row counts up in rcvTime order inside each receiver file."""
    df = pd.DataFrame(rows)
    df = df.sort_values(["receiver_file", "rcvTime"], kind="stable").reset_index(drop=True)
    df["source_row"] = df.groupby("receiver_file").cumcount().astype("int64")
    df["rcvTime"] = df["rcvTime"].astype("int64")
    df["sendTime"] = df["sendTime"].astype("int64")
    if drop_attack_type:
        df = df.drop(columns=["attack_type"])
    return df


def windowed(rows, drop_attack_type=False, shuffle_seed=None):
    """Rows -> (observations with window_id, window table) via Data Preparation audit windowing.

    shuffle_seed shuffles the observation rows afterwards, to show the builder does not depend on
    input row order.
    """
    observations, windows = create_windows(to_frame(rows, drop_attack_type), mode="audit")
    if shuffle_seed is not None:
        observations = observations.sample(frac=1.0, random_state=shuffle_seed).reset_index(drop=True)
    return observations, windows


def simulate_run(split, run, seed, n_vehicles=10, seconds=30, p_receive=0.6, replay_prob=0.08,
                 self_prob=0.02, skip_seconds=()):
    """Vehicles on a straight highway broadcast once per second. Returns receiver-log rows.

    Heading 90 (east) or 270 (west) matches the Classification convention: x = speed * sin(hed), y = speed * cos(hed).
    skip_seconds creates silent seconds, which become gap windows.
    """
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(0.0, 3000.0, n_vehicles)
    speed = rng.uniform(20.0, 30.0, n_vehicles)
    heading = rng.choice([90.0, 270.0], n_vehicles)
    lane = rng.choice([0.0, 3.5, 7.0], n_vehicles)
    sign = np.where(heading == 90.0, 1.0, -1.0)

    rows = []
    history = {s: [] for s in range(n_vehicles)}
    for sec in range(seconds):
        if sec in skip_seconds:
            continue
        base = sec * WINDOW_NS
        now = {s: (x0[s] + sign[s] * speed[s] * sec, lane[s]) for s in range(n_vehicles)}
        for s in range(n_vehicles):
            t_send = base + int(rng.integers(0, 400_000_000))
            history[s].append((t_send, (now[s][0], now[s][1], speed[s], heading[s])))
            for r in range(n_vehicles):
                if r != s and rng.random() < p_receive:
                    rows.append(row(split, run, receiver=r, sender=s,
                                    t_rcv=t_send + int(rng.integers(1_000_000, 5_000_000)), t_send=t_send,
                                    pos=now[s], spd=speed[s], hed=heading[s], recv_pos=now[r]))
            if rng.random() < self_prob:
                rows.append(row(split, run, receiver=s, sender=s, t_rcv=t_send + 2_000_000, t_send=t_send,
                                pos=now[s], spd=speed[s], hed=heading[s], recv_pos=now[s]))
        if rng.random() < replay_prob:
            s = int(rng.integers(n_vehicles))
            r = int(rng.integers(n_vehicles))
            old = [h for h in history[s] if h[0] < base - 3 * WINDOW_NS]
            if old and r != s:
                t_old, (x, y, spd, hed) = old[-1]
                rows.append(row(split, run, receiver=r, sender=s, t_rcv=base + 500_000_000, t_send=t_old,
                                attacker=1, pos=(x, y), spd=spd, hed=hed, recv_pos=now[r]))
    return rows


def simulate_dataset(seed=0):
    """Three splits, two runs in Train. Train run_a has a silent second pair (a gap)."""
    rows = []
    rows += simulate_run("Train", "run_a", seed + 1, seconds=30, skip_seconds=(12, 13))
    rows += simulate_run("Train", "run_b", seed + 2, seconds=30)
    rows += simulate_run("Validation", "run_a", seed + 3, seconds=25)
    rows += simulate_run("Test", "run_a", seed + 4, seconds=25)
    return rows
