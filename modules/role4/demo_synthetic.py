"""End-to-end interface check on random data. The scores mean nothing."""
import numpy as np
from bagged_trees import BaggedTrees, fuse_features
from feature_names import MODEL_FEATURE_NAMES as N
from temporal_features import temporal_features_batch

def make(n, seed):
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 4
    seq = rng.normal(size=(n, 10, 34)) + y[:, None, None]
    return fuse_features(rng.normal(size=(n, 128)), temporal_features_batch(seq)), y

model = BaggedTrees().fit(*make(200, 0), N, split="train")
res = model.evaluate(*make(80, 1), N)
print("trees:", len(model.model_.estimators_), "| synthetic accuracy:", res["accuracy"])
