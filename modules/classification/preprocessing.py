"""Train-fitted standardization used twice in the authors' code (both use population std).

1. Messages, 8 variables, BEFORE graphs and the 34 statistics:
       TrainScaler(floor=np.finfo(float).eps).fit(train_messages, split="train")
2. Windows, 98 columns [64 GAT | 34 stats] over retained Train graphs, BEFORE sequences:
       TrainScaler(floor=1e-6).fit(train_windows, split="train")
   Columns are scaled independently, so fitting the 34 stats alone gives the same stats.
A column whose std is below `floor` gets divisor 1. NaN input is rejected here
(the authors' code replaces non-finite message values with the train mean).
"""
import numpy as np


class TrainScaler:
    def __init__(self, floor):
        self.floor = floor
        self.mean_ = None

    @staticmethod
    def _check(X):
        X = np.asarray(X, float)
        if X.ndim != 2 or len(X) == 0 or not np.isfinite(X).all():
            raise ValueError("expected a finite, non-empty 2-D array")
        return X

    def fit(self, X, *, split):
        if split != "train":
            raise ValueError(f"fit accepts only split='train', got {split!r}")
        X = self._check(X)
        if len(X) < 2:
            raise ValueError("need at least two rows")
        self.mean_ = X.mean(0)
        std = X.std(0, ddof=1)
        self.scale_ = np.where(std < self.floor, 1.0, std)
        return self

    def transform(self, X):
        if self.mean_ is None:
            raise RuntimeError("call fit first")
        X = self._check(X)
        if X.shape[1] != len(self.mean_):
            raise ValueError(f"expected {len(self.mean_)} columns")
        return (X - self.mean_) / self.scale_
