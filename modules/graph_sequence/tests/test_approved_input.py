"""Tests for the approved Data Preparation inputs. They build a small standardized folder with the same layout and
manifest as Data Preparation's, so they run without the real data (the real-data check is in test_real_approved.py)."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from approved_input import ApprovedStandardization, load_approved_messages
from contracts import PHYSICAL_VARIABLES
from graph_builder import build_graphs, graph_index_table
from run_approved_pipeline import attach_attack_type, build_windows
from sequence_builder import build_sequences
from graph_statistics import fit_stat_scaler

SPLITS = {"Train": "train", "Validation": "validation", "Test": "test"}
SCENARIOS = {"Normal": ("normal", 0), "Replay": ("data_replay", 3)}
RAW = [f + "_raw" for f in PHYSICAL_VARIABLES]


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_standardized(folder, seed=0, n_windows=14, tamper=None):
    """Write a consistent standardized folder. tamper: optional callable(split, df) -> df for negative tests."""
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    frames = {}
    for split in SPLITS:
        rows = []
        for scen, (_, cls) in SCENARIOS.items():
            run = f"{scen}_run_{split}"
            for vid in range(3):
                receiver = f"veh_{vid}"
                for k in range(n_windows * 4):
                    sender = f"veh_{(vid + 1 + k % 2) % 4}"      # never the receiver itself
                    attacker = int(scen == "Replay" and k % 5 == 0)
                    rows.append(dict(
                        split=split, scenario=scen, run=run, receiver_file=f"{split}/{run}/{receiver}.json",
                        receiver_id=receiver, receiver_id_node=receiver, source_row=k, sender_id=sender,
                        sender_alias=k, messageID=k, sendTime=int(k * 300_000_000 + (vid * 1000)),
                        rcvTime=int(k * 300_000_000 + (vid * 1000) + 1_000_000),
                        attacker=attacker, class_id=cls if attacker else 0,
                        class_name={0: "Normal", 3: "Replay"}[cls if attacker else 0],
                        **{r: float(v) for r, v in zip(RAW, rng.normal([216_500, 452_300, 1, -3, 0, 0, 160, 185],
                                                                      [100, 250, 10, 20, 1, 1, 90, 80]))},
                    ))
        df = pd.DataFrame(rows)
        frames[split] = df
    train = frames["Train"]
    mean = train[RAW].to_numpy(float).mean(axis=0)
    std = train[RAW].to_numpy(float).std(axis=0, ddof=0)
    scale = np.where(std < 1e-12, 1.0, std)
    np.savez(folder / "physical_scaler.npz", features=np.array(PHYSICAL_VARIABLES), mean=mean, std=std,
             scale=scale, epsilon=1e-12)
    out_hash = {}
    for split, df in frames.items():
        z = (df[RAW].to_numpy(float) - mean) / scale
        for i, name in enumerate(PHYSICAL_VARIABLES):
            df[name] = z[:, i]
        if tamper is not None:
            df = tamper(split, df)
        path = folder / f"{SPLITS[split]}_standardized.parquet"
        df.to_parquet(path, index=False)
        out_hash[SPLITS[split]] = _sha(path)
    manifest = dict(
        population="All Train receiver observations", fit_split="Train",
        fit_observations=len(train), features=list(PHYSICAL_VARIABLES),
        standard_deviation="Population (ddof=0)", epsilon=1e-12, formula="(x - mean) / scale",
        zero_variance_rule="scale = 1", mean=mean.tolist(), std=std.tolist(), scale=scale.tolist(),
        input_sha256={}, output_sha256={**out_hash, "scaler": _sha(folder / "physical_scaler.npz")},
    )
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return folder


@pytest.fixture()
def std_dir(tmp_path):
    return make_standardized(tmp_path / "standardized")


def test_loads_and_drops_raw_columns(std_dir):
    messages, approved = load_approved_messages(std_dir)
    assert set(PHYSICAL_VARIABLES) <= set(messages.columns)
    assert not any(c in messages.columns for c in RAW), "raw physical columns must not reach the pipeline"
    assert approved.std_convention == "Population (ddof=0)"
    assert len(messages) == 3 * 2 * 3 * 14 * 4


def test_recomputed_standardization_matches_manifest(std_dir):
    messages, _ = load_approved_messages(std_dir)
    checks = messages.attrs["approved_checks"]
    assert checks["Train"]["max_abs_recompute_diff"] <= 1e-9
    assert checks["Train"]["train_pop_std_abs_dev_max"] <= 1e-8


def test_tampered_parquet_is_rejected(std_dir):
    path = std_dir / "validation_standardized.parquet"
    df = pd.read_parquet(path)
    df.loc[0, "position_x"] += 0.5
    df.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="does not match the manifest output hash"):
        load_approved_messages(std_dir)


def test_standardized_values_not_matching_raw_are_rejected(tmp_path):
    """A file whose standardized columns disagree with its raw columns is caught even if the hash is updated."""
    def corrupt(split, df):
        if split == "Test":
            df["speed_x"] = df["speed_x"] * 1.01          # stored values no longer equal (raw - mean) / scale
        return df
    folder = make_standardized(tmp_path / "bad", tamper=corrupt)
    with pytest.raises(ValueError, match="differ from the manifest"):
        load_approved_messages(folder)


def test_manifest_scaler_hash_is_checked(std_dir):
    (std_dir / "physical_scaler.npz").write_bytes((std_dir / "physical_scaler.npz").read_bytes() + b"x")
    with pytest.raises(ValueError, match="physical_scaler.npz does not match"):
        load_approved_messages(std_dir)


def test_standardized_rows_refuse_raw_only_tables():
    approved = ApprovedStandardization(features=PHYSICAL_VARIABLES, mean=np.zeros(8), scale=np.ones(8),
                                       std_convention="Population (ddof=0)", manifest_path="", scaler_sha256="")
    only_raw = pd.DataFrame({r: [1.0] for r in RAW})
    with pytest.raises(KeyError):
        approved.standardized_rows(only_raw)


def test_attack_types_come_from_the_scenario(std_dir):
    messages, _ = load_approved_messages(std_dir)
    messages = attach_attack_type(messages)
    assert set(messages.loc[messages["attacker"] == 1, "attack_type"]) == {"data_replay"}
    assert set(messages.loc[messages["attacker"] == 0, "attack_type"]) == {"normal"}


def test_rule_violation_is_rejected(tmp_path):
    def bad_label(split, df):
        if split == "Train":
            df.loc[df["scenario"] == "Replay", "class_id"] = 0   # attacker == 1 but class says normal
        return df
    folder = make_standardized(tmp_path / "labels", tamper=bad_label)
    with pytest.raises(ValueError, match="attack class_id|attack labels do not match"):
        load_approved_messages(folder)


def test_window_ids_are_stable_and_scenario_is_carried(std_dir):
    messages, approved = load_approved_messages(std_dir)
    messages = attach_attack_type(messages)
    obs1, win1 = build_windows(messages, "audit")
    obs2, win2 = build_windows(messages.sample(frac=1.0, random_state=3), "audit")
    assert sorted(win1["window_id"]) == sorted(win2["window_id"])
    assert win1["window_id"].str.match(r"^(Train|Validation|Test)/.+/audit/\d+$").all()

    graphs = build_graphs(obs1, win1, approved)
    index = graph_index_table(graphs)
    assert (index["graph_id"] == index["window_id"]).all()
    assert set(index["scenario"]) == {"Normal", "Replay"}
    assert (index.groupby("run")["scenario"].nunique() == 1).all()


def test_scenario_change_breaks_a_sequence(std_dir):
    """Consecutive Normal and Replay windows inside one run must not form one sequence."""
    messages, approved = load_approved_messages(std_dir)
    messages = attach_attack_type(messages)
    obs, win = build_windows(messages, "audit")
    index = graph_index_table(build_graphs(obs, win, approved))
    base = index.copy()
    for split in base["split"].unique():
        normal = base[(base["split"] == split) & (base["scenario"] == "Normal")]
        shift = int(normal["window_index"].max()) + 1
        replay = (base["split"] == split) & (base["scenario"] == "Replay")
        base.loc[replay, "run"] = normal["run"].iloc[0]                 # same run id, different scenario
        base.loc[replay, "window_index"] = base.loc[replay, "window_index"] + shift
        base.loc[replay, "window_start_ns"] = base.loc[replay, "window_start_ns"] + shift * 1_000_000_000
    stats = np.random.default_rng(0).normal(size=(len(base), 34))
    sets = build_sequences(base, stats)
    assert sets.report["boundary_reasons"].get("scenario_change", 0) == 3        # one per split
    for _, seq in sets.table.iterrows():
        assert seq["scenario"] in {"Normal", "Replay"}
        assert len(set(seq["window_ids"])) == 10


def test_second_stage_scaler_is_fitted_on_train_only(std_dir):
    messages, approved = load_approved_messages(std_dir)
    messages = attach_attack_type(messages)
    obs, win = build_windows(messages, "audit")
    graphs = build_graphs(obs, win, approved)
    index = graph_index_table(graphs)
    from graph_builder import graph_stats_matrix
    raw = graph_stats_matrix(graphs)
    scaler = fit_stat_scaler(index, raw)
    train_valid = ((index["split"] == "Train") & index["valid"].astype(bool)).to_numpy()
    assert np.allclose(scaler.mean_, raw[train_valid].mean(axis=0))
