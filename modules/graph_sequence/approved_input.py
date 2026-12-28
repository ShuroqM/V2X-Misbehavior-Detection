"""Data Preparation approved inputs: standardized observations and the approved scaler manifest.

Graph Construction does not fit its own physical scaler. It consumes:
  * standardized/manifest.json          the approved scaler (population std, ddof 0, fit on all Train
                                         receiver observations, eight features)
  * standardized/physical_scaler.npz    the same parameters in binary form
  * standardized/{train,validation,test}_standardized.parquet
                                         the observations, already standardized in place

Before any statistic is computed, `load_approved_messages` checks that:
  1. each parquet's sha256 equals the output hash in the manifest;
  2. the scaler file's sha256 equals the manifest hash;
  3. the standardized columns equal (raw - mean) / scale, recomputed from the `*_raw` columns in the
     same file, within 1e-9 (absolute);
  4. the Train split is standardized with mean 0 and population std 1 (sanity);
  5. the scenario, run and class columns agree with the labelling rule.

The `*_raw` columns are used only for these checks. They are dropped from the returned table, so no
statistic can be computed from raw physical values.

The circular-heading variant (standardized_circular/, nine features) is NOT used. The canonical
statistics are defined over the eight-feature manifest.
"""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from contracts import CLASS_IDS, NORMAL, PHYSICAL_VARIABLES, N_PHYS, TRAIN

SPLIT_FILES = {"Train": "train", "Validation": "validation", "Test": "test"}
SCENARIO_CLASS = {"Normal": NORMAL, "CPO": "constant_position_offset", "CSO": "constant_speed_offset",
                  "Replay": "data_replay"}
RAW_SUFFIX = "_raw"
RECOMPUTE_TOLERANCE = 1e-9
MESSAGE_COLUMNS = (
    "split", "scenario", "run", "receiver_file", "receiver_id", "source_row", "sender_id",
    "receiver_id_node", "messageID", "sendTime", "rcvTime", "attacker", "class_id", "class_name",
)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class ApprovedStandardization:
    """Frozen Data Preparation scaler, read from the approved manifest. Used only to label the provenance."""

    features: tuple
    mean: np.ndarray
    scale: np.ndarray
    std_convention: str
    manifest_path: str
    scaler_sha256: str

    def standardized_rows(self, messages):
        """Return (Z, bad): the eight standardized columns already stored by Data Preparation, and a mask of
        non-finite cells (replaced by 0 = the Train mean, as in the Graph Construction imputation rule)."""
        missing = [c for c in PHYSICAL_VARIABLES if c not in messages.columns]
        if missing:
            raise KeyError(f"standardized columns missing: {missing}")
        raw_like = [c for c in messages.columns if c.endswith(RAW_SUFFIX) and c[:-len(RAW_SUFFIX)] in PHYSICAL_VARIABLES]
        if raw_like and not set(raw_like).isdisjoint(PHYSICAL_VARIABLES):
            raise RuntimeError("raw physical columns must not be used for statistics")
        Z = messages[list(PHYSICAL_VARIABLES)].to_numpy(dtype=float)
        bad = ~np.isfinite(Z)
        Z = np.where(bad, 0.0, Z)
        return Z, bad


def _check_manifest(manifest, std_dir):
    features = tuple(manifest["features"])
    if features != PHYSICAL_VARIABLES:
        raise ValueError(f"manifest features {features} differ from the canonical order {PHYSICAL_VARIABLES}")
    if manifest.get("standard_deviation") != "Population (ddof=0)":
        raise ValueError("manifest does not declare the expected std convention")
    mean = np.asarray(manifest["mean"], dtype=float)
    scale = np.asarray(manifest["scale"], dtype=float)
    if mean.shape != (N_PHYS,) or scale.shape != (N_PHYS,) or (scale <= 0).any():
        raise ValueError("manifest mean and scale must be eight positive-scale entries")
    return features, mean, scale


def load_approved_messages(std_dir, splits=("Train", "Validation", "Test"), verify=True):
    """Return (messages, approved) for the requested splits.

    messages: one row per receiver observation with the eight standardized PHYSICAL_VARIABLES
              (no raw physical columns), plus identifiers, times, attacker and class.
    approved: ApprovedStandardization built from the manifest.
    """
    std_dir = Path(std_dir)
    manifest_path = std_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    features, mean, scale = _check_manifest(manifest, std_dir)
    scaler_path = std_dir / "physical_scaler.npz"
    scaler_sha = sha256_file(scaler_path)
    if verify and scaler_sha != manifest["output_sha256"]["scaler"]:
        raise ValueError("physical_scaler.npz does not match the manifest hash")
    npz = np.load(scaler_path, allow_pickle=True)
    if not np.allclose(npz["mean"], mean, rtol=0, atol=0) or not np.allclose(npz["scale"], scale, rtol=0, atol=0):
        raise ValueError("physical_scaler.npz parameters differ from the manifest")

    approved = ApprovedStandardization(
        features=features, mean=mean, scale=scale, std_convention=manifest["standard_deviation"],
        manifest_path=str(manifest_path), scaler_sha256=scaler_sha,
    )

    parts, checks = [], {}
    for split in splits:
        name = SPLIT_FILES[split]
        path = std_dir / f"{name}_standardized.parquet"
        if verify and sha256_file(path) != manifest["output_sha256"][name]:
            raise ValueError(f"{path.name} does not match the manifest output hash")
        df = pd.read_parquet(path)
        if df["split"].ne(split).any():
            raise ValueError(f"{path.name} contains rows from another split")

        raw_cols = [f + RAW_SUFFIX for f in PHYSICAL_VARIABLES]
        missing = [c for c in list(PHYSICAL_VARIABLES) + raw_cols if c not in df.columns]
        if missing:
            raise KeyError(f"{path.name}: missing columns {missing}")
        if verify:
            recomputed = (df[raw_cols].to_numpy(dtype=float) - mean) / scale
            stored = df[list(PHYSICAL_VARIABLES)].to_numpy(dtype=float)
            worst = float(np.nanmax(np.abs(recomputed - stored))) if stored.size else 0.0
            if not worst <= RECOMPUTE_TOLERANCE:
                raise ValueError(f"{path.name}: standardized values differ from the manifest by {worst}")
            checks[split] = {"max_abs_recompute_diff": worst}
            if split == TRAIN:
                pop_mean = stored.mean(axis=0)
                pop_std = stored.std(axis=0, ddof=0)
                if not (np.allclose(pop_mean, 0, atol=1e-8) and np.allclose(pop_std, 1, atol=1e-8)):
                    raise ValueError("Train standardized columns are not mean 0 and population std 1")
                checks[split]["train_mean_abs_max"] = float(np.abs(pop_mean).max())
                checks[split]["train_pop_std_abs_dev_max"] = float(np.abs(pop_std - 1).max())

        df = df.drop(columns=raw_cols)           # raw values leave the pipeline here
        check_observation_rules(df, split)
        parts.append(df)

    messages = pd.concat(parts, ignore_index=True)
    messages.attrs["approved_checks"] = checks
    messages.attrs["manifest_sha_scaler"] = scaler_sha
    return messages, approved


def check_observation_rules(df, split):
    """Rules that must hold for every observation before it is used."""
    for col in ("sender_id", "receiver_id", "receiver_file", "run", "scenario"):
        if df[col].isna().any():
            raise ValueError(f"{split}: missing {col}")
    if not df["attacker"].isin([0, 1]).all():
        raise ValueError(f"{split}: attacker must be 0 or 1")
    if (df["rcvTime"] < df["sendTime"]).any():
        raise ValueError(f"{split}: a message is received before it was sent")
    if (df["receiver_id"].astype(str) != df["receiver_id_node"].astype(str)).any():
        raise ValueError(f"{split}: receiver_id and receiver_id_node disagree")
    unknown = sorted(set(df["scenario"].unique()) - set(SCENARIO_CLASS))
    if unknown:
        raise ValueError(f"{split}: unknown scenario names {unknown}")
    normal = df["attacker"].eq(0)
    if not df.loc[normal, "class_id"].eq(0).all():
        raise ValueError(f"{split}: normal messages must have class_id 0")
    attack = ~normal
    if (df.loc[attack, "class_id"] == 0).any():
        raise ValueError(f"{split}: attacker == 1 rows must carry an attack class_id")
    attack_expected = df.loc[attack, "scenario"].map(lambda s: CLASS_IDS[SCENARIO_CLASS[s]])
    if not df.loc[attack, "class_id"].eq(attack_expected).all():
        raise ValueError(f"{split}: attack labels do not match their scenario")
    runs = df.groupby("scenario")["run"].nunique()
    if (runs != 1).any():
        raise ValueError(f"{split}: a scenario spans more than one run")
    scen = df.groupby("run")["scenario"].nunique()
    if (scen != 1).any():
        raise ValueError(f"{split}: a run contains more than one scenario")
    return True
