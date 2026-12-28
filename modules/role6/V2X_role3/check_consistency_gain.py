"""Validation-only check of the consistency features, straight from the package's own handoff files.

    python check_consistency_gain.py --handoff handoff/audit

Train -> Validation only. Test rows are never used. Authors' tree settings (bagged trees, sqrt features, balanced class
weights, leaf size chosen on Validation from 1/2/3/6). Prints accuracy with and without the new features.
"""
import argparse
import numpy as np
import pandas as pd
from sklearn.ensemble import BaggingClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.tree import DecisionTreeClassifier


def fit_eval(F, y, tr, va, seeds=3):
    best = None
    for leaf in (1, 2, 3, 6):
        accs, preds = [], []
        for s in range(seeds):
            m = BaggingClassifier(DecisionTreeClassifier(min_samples_leaf=leaf, max_features=int(np.ceil(np.sqrt(F.shape[1]))),
                                  class_weight="balanced"), n_estimators=100, n_jobs=2, random_state=2022 + s).fit(F[tr], y[tr])
            p = m.predict(F[va]); accs.append(accuracy_score(y[va], p)); preds.append(p)
        if best is None or np.mean(accs) > best[1]:
            best = (leaf, float(np.mean(accs)), preds[0])
    leaf, acc, p = best
    return dict(leaf=leaf, val_acc=round(acc, 4), macro_f1=round(f1_score(y[va], p, average="macro"), 4),
                recall=recall_score(y[va], p, average=None).round(3).tolist())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--handoff", required=True); a = ap.parse_args()
    idx = pd.read_csv(f"{a.handoff}/sequence_index.csv.gz")
    s = np.load(f"{a.handoff}/sequence_stats_34.npz", allow_pickle=True)
    c = np.load(f"{a.handoff}/sequence_consistency_87.npz", allow_pickle=True)
    assert np.array_equal(s["sequence_id"], c["sequence_id"]) and (idx.sequence_id.values == s["sequence_id"]).all()
    X = s["stats"]; y = idx.label_id.values; sp = idx.split.values
    f170 = np.concatenate([X.mean(1), X.std(1, ddof=1), X.min(1), X.max(1), X[:, -1, :]], 1)
    tr, va = sp == "Train", sp == "Validation"
    print("recall order: normal, constant_position_offset, constant_speed_offset, data_replay")
    print("170 physical features      :", fit_eval(f170, y, tr, va))
    print("170 + 87 consistency (257) :", fit_eval(np.concatenate([f170, c["features"]], 1), y, tr, va))


if __name__ == "__main__":
    main()
