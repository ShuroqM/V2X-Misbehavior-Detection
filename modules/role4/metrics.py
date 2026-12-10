"""Classification metrics. Confusion matrix: rows = true, columns = predicted.

A 0/0 ratio is reported as 0. Macro values average over every class in `labels`,
so pass only the classes in scope (Week 1 real data: labels=(0, 3)).
Two macro-F1 values are returned:
  macro_f1_per_class mean of per-class F1; matches the authors' code and result files
  macro_f1_paper     2PR/(P+R) from macro precision P and macro recall R (paper text)
"""
import numpy as np


def _ratio(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.divide(a, b, out=np.zeros_like(a), where=b != 0)


def confusion_matrix(y_true, y_pred, labels=(0, 1, 2, 3)):
    y_true, y_pred, labels = np.asarray(y_true), np.asarray(y_pred), list(labels)
    if y_true.ndim != 1 or y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("y_true and y_pred must be equal-length, non-empty 1-D arrays")
    if len(set(labels)) != len(labels):
        raise ValueError("duplicate labels")
    unknown = (set(y_true.tolist()) | set(y_pred.tolist())) - set(labels)
    if unknown:
        raise ValueError(f"values outside labels: {sorted(unknown)}")
    pos = {v: i for i, v in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for t, p in zip(y_true.tolist(), y_pred.tolist()):
        cm[pos[t], pos[p]] += 1
    return cm


def classification_metrics(y_true, y_pred, labels=(0, 1, 2, 3)):
    cm = confusion_matrix(y_true, y_pred, labels)
    tp = np.diag(cm)
    precision = _ratio(tp, cm.sum(0))
    recall = _ratio(tp, cm.sum(1))
    f1 = _ratio(2 * precision * recall, precision + recall)
    mp, mr = precision.mean(), recall.mean()
    return {
        "labels": list(labels),
        "accuracy": float(tp.sum() / cm.sum()),
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "f1": f1.tolist(),
        "support": cm.sum(1).tolist(),
        "macro_precision": float(mp),
        "macro_recall": float(mr),
        "macro_f1_paper": float(_ratio(2 * mp * mr, mp + mr)),
        "macro_f1_per_class": float(f1.mean()),
        "confusion_matrix": cm.tolist(),
    }
