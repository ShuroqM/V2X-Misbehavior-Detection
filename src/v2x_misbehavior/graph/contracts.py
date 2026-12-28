"""Graph Construction contracts: constants, names, and the approved node-key convention.

Nothing in this module reads data. Other modules import these values so that each constant
has exactly one definition.
"""
from dataclasses import dataclass

# Windowing (Data Preparation): one-second, half-open windows on int64 nanosecond timestamps.
WINDOW_NS = 1_000_000_000

# Sequence rules (Classification handoff v2, rule 6; Graph Construction brief, step 8).
SEQ_LEN = 10
STRIDE = 1                          # fixed by the brief; not a parameter
MAX_TIME_STEP_NS = 1_500_000_000    # consecutive graph windows must be at most 1.5 s apart

# Exact split name used by Data Preparation.
TRAIN = "Train"

# Eight physical variables. Names and order CONFIRMED by Classification (handoff v2, 5 Dec 2026).
PHYSICAL_VARIABLES = (
    "position_x", "position_y", "speed_x", "speed_y",
    "acceleration_x", "acceleration_y", "heading", "distance",
)
N_PHYS = len(PHYSICAL_VARIABLES)

# 34 graph statistics (graph_statistics.py documents the slot order).
N_STATS = 34
N_GAT = 64                          # Neural Models block; model input is [64 GAT | 34 stats] = 98 columns
N_INPUT = N_GAT + N_STATS

# Class names and ids: Classification README. The Week 1 subset holds only normal and data_replay.
NORMAL = "normal"
CLASS_IDS = {
    NORMAL: 0,
    "constant_position_offset": 1,
    "constant_speed_offset": 2,
    "data_replay": 3,
}
# Data Preparation's `attacker` column is binary and the subset has one attack class, so attacker == 1
# maps to this class unless the message table carries an `attack_type` column.
SUBSET_ATTACK_TYPE = "data_replay"

# Inside a window, the last retained row per sender in this order supplies that sender's features.
# Ties are broken by receiver_file, then source_row, so the order is deterministic.
ORDER_COLUMN = "rcvTime"


@dataclass(frozen=True)
class NodeKeyContract:
    """How sender and receiver endpoints become one graph node key.

    `confirmed` means the team has signed off, not just that the data supports it. The working
    contract maps sender_id and receiver filename id into one key space. On the real InTAS subset,
    71% of ids (810 compared) have a receiver log that matches their own broadcasts to within 1 m
    (median 0.14 m); the remaining ids do not match, so the contract is not fully verified. See
    run_real_subset.py (namespace_evidence) and README, open item 1.
    """

    name: str
    sender_column: str
    receiver_column: str
    confirmed: bool


P0_NODE_KEYS = NodeKeyContract(
    name="team-approved contract: sender_id and receiver filename id share one key space",
    sender_column="sender_id",
    receiver_column="receiver_id",
    confirmed=True,
)
