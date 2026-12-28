"""The one final Test run: physical-only and fused models, same run, same protocol.

    python final_test.py run_config.json frozen_config.json --out final_test_out

It refuses to start unless
  1. the descriptor contract is approved and is the one that was frozen,
  2. frozen_config.json is untouched and Train/Validation inputs still match their checksums,
  3. Mariam's handoff manifest matches her Test embeddings file.
Then it writes final_test.lock BEFORE reading any Test label. A second run is refused.
If a run dies half way, the lock stays; deleting it is a decision for the team, not for this script.
"""
import argparse
import json
import os

import numpy as np

from alignment import AlignmentError
from bagged_trees import BaggedTrees
from feature_names import MODEL_FEATURE_NAMES, TEMPORAL_NAMES, CLASS_NAMES
from pipeline import (check_splits_isolated, contract_hash, load_split, read_json, scaler_request,
                      sha256_file, sha256_json, versions, CONTRACT_FILE)

MODELS = {"physical_only": ("physical", TEMPORAL_NAMES), "fused": ("fused", MODEL_FEATURE_NAMES)}


class NotReady(RuntimeError):
    pass


def preflight(cfg, frozen):
    body = {k: v for k, v in frozen.items() if k != "frozen_sha256"}
    if sha256_json(body) != frozen["frozen_sha256"]:
        raise NotReady("frozen_config.json was edited after it was written")
    contract = read_json(CONTRACT_FILE)
    if contract.get("status") != "approved" or not contract.get("approved_by"):
        raise NotReady("descriptor contract is not approved by the Team Leader yet")
    if contract_hash(contract) != frozen["descriptor_contract_sha256"]:
        raise NotReady("descriptor contract changed after the freeze; re-run develop.py")
    for split, files in frozen["input_sha256"].items():
        for key, want in files.items():
            if sha256_file(cfg["files"][split][key]) != want:
                raise NotReady(f"{split} {key} file changed after the freeze")
    for k in ("seed", "class_scope", "n_estimators"):
        if cfg[k] != frozen[k]:
            raise NotReady(f"run config {k} differs from the frozen value")
    if cfg.get("stats_scaling", "none") != frozen["stats_scaling"]:
        raise NotReady("stats_scaling differs from the frozen value")
    man = read_json(cfg["test_handoff_manifest"])
    emb = cfg["files"]["test"]["embeddings"]
    if sha256_file(emb) != man["sha256"]:
        raise NotReady("Test embeddings do not match Mariam's handoff checksum")
    return man


def run(cfg, frozen, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    man = preflight(cfg, frozen)
    scope = tuple(frozen["class_scope"])
    scaling = frozen["stats_scaling"]
    tr, scaler = load_split("train", cfg["files"]["train"], scope, scaler_request(scaling, cfg["files"]["train"]))
    va, _ = load_split("validation", cfg["files"]["validation"], scope, scaler)
    te, _ = load_split("test", cfg["files"]["test"], scope, scaler)
    check_splits_isolated([tr, va, te])
    if man.get("n_sequences") is not None and man["n_sequences"] != len(te.y):
        raise AlignmentError(f"handoff says {man['n_sequences']} sequences, Test index has {len(te.y)}")

    # IDs are verified above; nothing has been predicted yet. Lock now.
    lock = os.path.join(out_dir, "final_test.lock")
    try:
        with open(lock, "x") as f:
            f.write("started\n")
    except FileExistsError:
        raise NotReady(f"{lock} exists: the final Test run was already started") from None

    results = {}
    for name, (attr, names) in MODELS.items():
        p = frozen["models"][name]
        m = BaggedTrees(n_estimators=frozen["n_estimators"], min_samples_leaf=p["min_samples_leaf"],
                        max_features=p["max_features"], random_state=frozen["seed"], expected_names=names)
        m.fit(getattr(tr, attr), tr.y, names, split="train")
        res = m.evaluate(getattr(te, attr), te.y, names, labels=scope)
        res["settings"] = {**m.params, "n_features": len(names)}
        results[name] = res

    out = {"split": "test", "evaluation_unit": "one ten-window sequence",
           "class_scope": [{"id": i, "name": CLASS_NAMES[i]} for i in scope],
           "seed": frozen["seed"], "n_test_sequences": len(te.y),
           "fit_on": "train only", "stats_scaling": scaling,
           "frozen_sha256": frozen["frozen_sha256"],
           "test_embeddings_sha256": man["sha256"], "versions": versions(),
           "team_results": results,
           "paper_results": "not entered here; kept separate on purpose"}
    with open(os.path.join(out_dir, "final_test_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    with open(os.path.join(out_dir, "final_test_report.md"), "w") as f:
        f.write(report_md(out))
    with open(lock, "w") as f:
        f.write("completed\n")
    return out


def _table(rows):
    return "\n".join("| " + " | ".join(str(c) for c in r) + " |" for r in rows)


def report_md(o):
    scope = [c["id"] for c in o["class_scope"]]
    names = [c["name"] for c in o["class_scope"]]
    L = [f"# Final Test results (team run)", "",
         f"- Split: test, {o['n_test_sequences']} sequences. Unit: {o['evaluation_unit']}.",
         f"- Classes: {', '.join(f'{i} {n}' for i, n in zip(scope, names))}",
         f"- Seed: {o['seed']}. Models fitted on Train only; settings chosen on Validation, frozen before this run.",
         f"- Window-statistics second scaling: {o['stats_scaling']}",
         f"- Frozen config sha256: `{o['frozen_sha256'][:16]}...`", "",
         "These are team results. Paper numbers are not mixed in here.", "",
         "## Summary", "",
         _table([["Model", "Accuracy", "Macro-F1 (mean of per-class F1)", "Macro-F1 (paper formula)"]] +
                [["---"] * 4] +
                [[m, f"{r['accuracy']:.4f}", f"{r['macro_f1_per_class']:.4f}", f"{r['macro_f1_paper']:.4f}"]
                 for m, r in o["team_results"].items()]), ""]
    for m, r in o["team_results"].items():
        L += [f"## {m}", "",
              _table([["Class", "Precision", "Recall", "F1", "Support"], ["---"] * 5] +
                     [[n, f"{r['precision'][k]:.4f}", f"{r['recall'][k]:.4f}", f"{r['f1'][k]:.4f}", r["support"][k]]
                      for k, n in enumerate(names)]), "",
              "Confusion matrix (rows true, columns predicted, class order as above):", "", "```"]
        L += [" ".join(f"{v:6d}" for v in row) for row in r["confusion_matrix"]]
        L += ["```", ""]
    return "\n".join(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("frozen")
    ap.add_argument("--out", default="final_test_out")
    a = ap.parse_args()
    try:
        run(read_json(a.config), read_json(a.frozen), a.out)
    except (NotReady, AlignmentError) as e:
        raise SystemExit(f"NOT RUN: {e}")
    print("done, see", a.out)
