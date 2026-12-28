"""Fixed feature order shared by Graph Construction, Classification and Neural Models. See feature_spec.md."""

# Names and order from the authors' code (cfg.featureNames in 1Experiments.m and 2Experiments.m).
PHYSICAL_VARIABLES = (
    "position_x", "position_y", "speed_x", "speed_y",
    "acceleration_x", "acceleration_y", "heading", "distance",
)
GRAPH_STATS = ("mean", "std", "min", "max")
GRAPH_STAT_NAMES = tuple(
    f"{s}__{v}" for s in GRAPH_STATS for v in PHYSICAL_VARIABLES
) + ("log_message_count", "graph_density")

# Set and order: paper Sec. 2.4 and sequenceSummaryStandalone in the authors' code.
DESCRIPTORS = ("seq_mean", "seq_std", "seq_min", "seq_max", "seq_last")
TEMPORAL_NAMES = tuple(f"{d}__{c}" for d in DESCRIPTORS for c in GRAPH_STAT_NAMES)

BILSTM_NAMES = tuple(f"bilstm_{i:03d}" for i in range(128))
MODEL_FEATURE_NAMES = BILSTM_NAMES + TEMPORAL_NAMES

CLASS_NAMES = ("normal", "constant_position_offset", "constant_speed_offset", "data_replay")

assert len(GRAPH_STAT_NAMES) == 34 and len(TEMPORAL_NAMES) == 170
assert len(MODEL_FEATURE_NAMES) == 298 == len(set(MODEL_FEATURE_NAMES))
