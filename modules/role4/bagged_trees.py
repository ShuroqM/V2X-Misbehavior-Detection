"""Bagged Trees over 298 features = 128 BiLSTM + 170 temporal physical.

Implemented with scikit-learn RandomForestClassifier (bootstrap samples, Gini,
per-split feature subsampling, argmax of averaged tree probabilities).
The paper does not name its software, so this is not guaranteed to be identical.
No feature scaling happens here: tree splits do not need it.

Setting             Value                    Source
n_estimators        800                      paper Table 4 (released scripts use 150 and 500)
bootstrap           True                     paper; fitcensemble 'Bag' in code
criterion           gini                     paper Sec. 2.4
class prior         uniform                  paper and code; class_weight="balanced" approximates it
min_samples_leaf    1                        paper Table 4 (released scripts search other lists)
max_features        18 = ceil(sqrt(298))     authors' code
selection metric    validation accuracy      authors' code
random_state        2022                     paper reference seed; use here is our choice
max_depth etc.      library defaults         not matched to MATLAB

The authors' code refits the final ensemble on Train+Validation. This wrapper does
NOT: the Week 1 team rule forbids training on Validation.
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from feature_names import MODEL_FEATURE_NAMES, BILSTM_NAMES, TEMPORAL_NAMES, CLASS_NAMES
from leakage_guard import check_model_matrix
from metrics import classification_metrics

LEAF_CANDIDATES = (1, 3, 5, 10, 20)          # paper
MAX_FEATURES = 18                            # ceil(sqrt(298)), authors' code
LABELS = tuple(range(len(CLASS_NAMES)))


def fuse_features(bilstm, temporal):
    """[n,128] + [n,170] -> [n,298]. Rows must already be aligned by sequence ID."""
    b, t = np.asarray(bilstm), np.asarray(temporal)
    if b.ndim != 2 or t.ndim != 2 or b.shape[1] != len(BILSTM_NAMES) \
            or t.shape[1] != len(TEMPORAL_NAMES) or len(b) != len(t):
        raise ValueError(f"expected [n,128] and [n,170], got {b.shape} and {t.shape}")
    return np.hstack([b, t])


class BaggedTrees:
    def __init__(self, n_estimators=800, min_samples_leaf=1, max_features=MAX_FEATURES,
                 random_state=2022, n_jobs=-1, expected_names=MODEL_FEATURE_NAMES):
        # expected_names: MODEL_FEATURE_NAMES for the fused model (298),
        # TEMPORAL_NAMES for the physical-only baseline (170).
        self.expected_names = tuple(expected_names)
        self.params = dict(
            n_estimators=n_estimators, min_samples_leaf=min_samples_leaf,
            max_features=max_features, random_state=random_state, n_jobs=n_jobs,
            bootstrap=True, criterion="gini", class_weight="balanced",
        )
        self.model_ = None

    def fit(self, X_train, y_train, feature_names, *, split):
        if split != "train":
            raise ValueError(f"fit accepts only split='train', got {split!r}")
        X = check_model_matrix(X_train, feature_names, self.expected_names)
        y = self._labels(y_train, len(X))
        if len(np.unique(y)) < 2:
            raise ValueError("training data needs at least two classes")
        self.model_ = RandomForestClassifier(**self.params).fit(X, y)
        return self

    @staticmethod
    def _labels(y, n):
        y = np.asarray(y)
        if y.shape != (n,) or y.dtype.kind not in "iu" or not np.isin(y, LABELS).all():
            raise ValueError(f"y must be {n} integer class ids in {LABELS}")
        return y

    def _check(self, X, feature_names):
        if self.model_ is None:
            raise RuntimeError("call fit first")
        return check_model_matrix(X, feature_names, self.expected_names)

    def predict_proba(self, X, feature_names):
        """[n, 4] in CLASS_NAMES order; classes absent from Train get 0."""
        X = self._check(X, feature_names)
        p = self.model_.predict_proba(X)
        out = np.zeros((len(p), len(LABELS)))
        out[:, self.model_.classes_] = p
        return out

    def predict(self, X, feature_names):
        return self.predict_proba(X, feature_names).argmax(1)

    def evaluate(self, X, y, feature_names, labels=LABELS):
        pred = self.predict(X, feature_names)
        return classification_metrics(self._labels(y, len(pred)), pred, labels)


def select_on_validation(X_train, y_train, X_val, y_val, feature_names,
                         leaf_candidates=LEAF_CANDIDATES,
                         max_features_candidates=(MAX_FEATURES,),
                         labels=LABELS, **kwargs):
    """Fit on Train only, rank on Validation by accuracy (as in the authors' code).

    Ties keep the earliest candidate. Test data is not an argument by design.
    Returns (best_model, results).
    """
    best, best_score, results = None, -1.0, []
    for leaf in leaf_candidates:
        for mf in max_features_candidates:
            m = BaggedTrees(min_samples_leaf=leaf, max_features=mf, **kwargs)
            m.fit(X_train, y_train, feature_names, split="train")
            score = m.evaluate(X_val, y_val, feature_names, labels)["accuracy"]
            results.append({"min_samples_leaf": leaf, "max_features": mf, "val_accuracy": score})
            if score > best_score:
                best, best_score = m, score
    return best, results
