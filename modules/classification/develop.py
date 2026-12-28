"""Development run: fit on Train, choose min_samples_leaf on Validation, write frozen_config.json.

Test files are never opened here. Usage:
    python develop.py run_config.json --out frozen_config.json
"""
import argparse
import json

from bagged_trees import select_on_validation
from feature_names import MODEL_FEATURE_NAMES, TEMPORAL_NAMES
from pipeline import (check_splits_isolated, contract_hash, load_split, read_json, scaler_request,
                      sha256_file, sha256_json, versions, CONTRACT_FILE)

MODELS = {"physical_only": ("physical", TEMPORAL_NAMES), "fused": ("fused", MODEL_FEATURE_NAMES)}


def develop(cfg):
    scope = cfg["class_scope"]
    scaling = cfg.get("stats_scaling", "none")
    req = scaler_request(scaling, cfg["files"]["train"])
    tr, scaler = load_split("train", cfg["files"]["train"], scope, req)
    va, _ = load_split("validation", cfg["files"]["validation"], scope, scaler)
    check_splits_isolated([tr, va])

    frozen = {"seed": cfg["seed"], "class_scope": scope, "stats_scaling": scaling,
              "n_estimators": cfg["n_estimators"], "models": {}}
    for name, (attr, names) in MODELS.items():
        _, results = select_on_validation(
            getattr(tr, attr), tr.y, getattr(va, attr), va.y, names,
            leaf_candidates=tuple(cfg["leaf_candidates"]), labels=tuple(scope),
            n_estimators=cfg["n_estimators"], random_state=cfg["seed"], expected_names=names)
        best = max(results, key=lambda r: r["val_accuracy"])      # max() keeps the earliest tie
        frozen["models"][name] = {"min_samples_leaf": best["min_samples_leaf"],
                                  "max_features": best["max_features"],
                                  "validation_search": results}
    contract = read_json(CONTRACT_FILE)
    frozen["descriptor_contract_sha256"] = contract_hash(contract)
    frozen["descriptor_status_at_freeze"] = contract["status"]
    frozen["input_sha256"] = {s: {k: sha256_file(p) for k, p in cfg["files"][s].items()}
                              for s in ("train", "validation")}
    frozen["n_sequences"] = {"train": len(tr.y), "validation": len(va.y)}
    frozen["versions"] = versions()
    frozen["frozen_sha256"] = sha256_json(frozen)
    return frozen


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--out", default="frozen_config.json")
    a = ap.parse_args()
    out = develop(read_json(a.config))
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)
    for m, v in out["models"].items():
        print(f"{m}: min_samples_leaf={v['min_samples_leaf']}")
    print("descriptor contract at freeze:", out["descriptor_status_at_freeze"])
    print("wrote", a.out)
