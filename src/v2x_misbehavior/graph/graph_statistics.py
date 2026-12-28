"""The 34 graph-level statistics (fixed order) and the second, Train-fitted scaler.

Slot order (index -> name):
    0-7    mean of each physical variable          mean__<variable>
    8-15   sample std (ddof 1; 0 when M = 1)       std__<variable>
    16-23  minimum                                  min__<variable>
    24-31  maximum                                  max__<variable>
    32     log_message_count = ln(1 + M)
    33     graph_density     = E / max(N(N - 1), 1)

Conventions (these reproduce the authors' fixture, tests/fixtures/graph_stats_fixture.json):
  * each variable statistic runs over all retained message rows of the window, not over nodes;
  * values are message-standardized (graph_builder.MessageScaler) before these functions see them;
  * M = retained message rows (self-messages already removed), N = nodes,
    E = distinct directed non-self edges (repeated messages count once, self-loops never count).
"""
import numpy as np

try:
    from .contracts import N_PHYS, N_STATS, PHYSICAL_VARIABLES, TRAIN
except ImportError:  # legacy standalone/test import
    from contracts import N_PHYS, N_STATS, PHYSICAL_VARIABLES, TRAIN

STAT_BLOCKS = ("mean", "std", "min", "max")
STAT_NAMES = (
    tuple(f"{block}__{var}" for block in STAT_BLOCKS for var in PHYSICAL_VARIABLES)
    + ("log_message_count", "graph_density")
)
assert len(STAT_NAMES) == N_STATS

# Floor for the second-stage scaler (Classification preprocessing; the message-level floor is eps).
SECOND_STAGE_FLOOR = 1e-6


def compute_graph_statistics(Z, n_nodes, n_non_self_edges):
    """34 statistics for one graph.

    Z: [M, 8] message-standardized rows of the retained messages (M >= 1).
    n_nodes: number of nodes N.
    n_non_self_edges: number of distinct directed sender -> receiver edges with sender != receiver.
    """
    Z = np.asarray(Z, dtype=float)
    if Z.ndim != 2 or Z.shape[1] != N_PHYS or Z.shape[0] < 1:
        raise ValueError(f"expected [M >= 1, {N_PHYS}] message rows, got shape {Z.shape}")
    if not np.isfinite(Z).all():
        raise ValueError("non-finite message values: impute before computing statistics")
    n_nodes, n_edges = int(n_nodes), int(n_non_self_edges)
    if n_nodes < 0 or n_edges < 0:
        raise ValueError("node and edge counts must be non-negative")
    possible = n_nodes * (n_nodes - 1)
    if n_edges > possible:
        raise ValueError(f"{n_edges} edges exceed N(N-1) = {possible}")

    m = Z.shape[0]
    std = Z.std(axis=0, ddof=1) if m > 1 else np.zeros(N_PHYS)
    density = n_edges / max(possible, 1)
    out = np.concatenate([
        Z.mean(axis=0),
        std,
        Z.min(axis=0),
        Z.max(axis=0),
        [np.log1p(m), density],
    ])
    assert out.shape == (N_STATS,)
    return out


class StatScaler:
    """Second standardization of the 34 statistics, fitted on Train valid graphs only.

    Sample std (ddof 1). A column whose std is below SECOND_STAGE_FLOOR uses divisor 1.
    Columns are scaled independently, so fitting these 34 columns gives the same values as
    fitting the full [64 GAT | 34 stats] block (Classification preprocessing docstring).
    """

    def __init__(self, mean, scale):
        mean = np.asarray(mean, dtype=float)
        scale = np.asarray(scale, dtype=float)
        if mean.shape != (N_STATS,) or scale.shape != (N_STATS,):
            raise ValueError("mean and scale must have 34 entries")
        self.mean_ = mean
        self.scale_ = scale

    @classmethod
    def fit(cls, stats):
        X = np.asarray(stats, dtype=float)
        if X.ndim != 2 or X.shape[1] != N_STATS:
            raise ValueError(f"expected [G, {N_STATS}] statistics, got {X.shape}")
        if X.shape[0] < 2 or not np.isfinite(X).all():
            raise ValueError("need at least two finite Train graphs to fit the stat scaler")
        mean = X.mean(axis=0)
        sd = X.std(axis=0, ddof=1)
        scale = np.where(sd < SECOND_STAGE_FLOOR, 1.0, sd)
        return cls(mean, scale)

    def transform(self, stats):
        X = np.asarray(stats, dtype=float)
        if X.ndim != 2 or X.shape[1] != N_STATS:
            raise ValueError(f"expected [G, {N_STATS}] statistics, got {X.shape}")
        return (X - self.mean_) / self.scale_  # NaN rows (invalid graphs) stay NaN


def fit_stat_scaler(graph_index, stats):
    """Fit the second-stage scaler on valid Train graphs. `graph_index` needs split and valid columns."""
    valid_train = ((graph_index["split"] == TRAIN) & graph_index["valid"].astype(bool)).to_numpy()
    return StatScaler.fit(np.asarray(stats, dtype=float)[valid_train])
