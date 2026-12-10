import numpy as np
import pandas as pd
import pytest

from contracts import MAX_TIME_STEP_NS, N_STATS, SEQ_LEN, WINDOW_NS
from graph_builder import GRAPH_INDEX_COLUMNS
from labels import resolve_label
from sequence_builder import assemble_inputs, build_sequences, expected_sequence_count


def run_frame(split, run, indices, invalid=(), labels=None, shift_from=None):
    """Graph-index rows for one run. shift_from=(i, ns) moves every window with index >= i by ns."""
    labels = labels or {}
    rows = []
    for idx in indices:
        start = idx * WINDOW_NS
        if shift_from is not None and idx >= shift_from[0]:
            start += shift_from[1]
        valid = idx not in invalid
        rows.append(dict(
            window_id=f"{split}/{run}/audit/{idx}",
            split=split,
            run=run,
            window_index=idx,
            window_start_ns=start,
            valid=valid,
            exclusion_reason=None if valid else "no_non_self_messages",
            label=labels.get(idx, "normal") if valid else None,
            label_id=None,
        ))
    return pd.DataFrame(rows, columns=GRAPH_INDEX_COLUMNS)


def combine(*frames):
    return pd.concat(frames, ignore_index=True)


def stats_for(df):
    return np.arange(len(df) * N_STATS, dtype=float).reshape(len(df), N_STATS)


def window_indices(sequence_row):
    return [int(w.rsplit("/", 1)[1]) for w in sequence_row.window_ids]


# ----------------------------------------------------------------- boundaries

def test_missing_window_is_a_gap_and_no_sequence_crosses_it():
    g = run_frame("Train", "a", list(range(0, 10)) + list(range(11, 21)))   # index 10 missing
    sets = build_sequences(g, stats_for(g))
    assert sets.report["segment_lengths"] == [10, 10]
    assert len(sets.table) == 2
    for _, seq in sets.table.iterrows():
        idx = window_indices(seq)
        assert idx == list(range(idx[0], idx[0] + SEQ_LEN))
    assert sets.report["boundary_reasons"].get("time_gap") == 1


def test_time_step_above_1_5_seconds_breaks_even_when_index_is_consecutive():
    g = run_frame("Train", "a", list(range(0, 20)), shift_from=(10, MAX_TIME_STEP_NS + 500_000_000))
    sets = build_sequences(g, stats_for(g))
    assert sets.report["segment_lengths"] == [10, 10]
    assert len(sets.table) == 2
    assert sets.report["boundary_reasons"] == {"time_gap": 1}


def test_step_of_exactly_1_5_seconds_does_not_break():
    g = run_frame("Train", "a", list(range(0, 20)), shift_from=(10, 500_000_000))
    sets = build_sequences(g, stats_for(g))
    assert sets.report["segment_lengths"] == [20]
    assert len(sets.table) == 11


def test_invalid_window_is_a_boundary():
    g = run_frame("Train", "a", list(range(0, 20)), invalid={10})
    sets = build_sequences(g, stats_for(g))
    assert sets.report["segment_lengths"] == [9, 10]
    assert len(sets.table) == 1
    seq = window_indices(sets.table.iloc[0])
    assert seq == list(range(0, 10)) or seq == list(range(11, 21))
    assert 10 not in seq
    assert sets.report["boundary_reasons"] == {"invalid_graph": 2}


def test_split_and_run_are_never_crossed():
    g = combine(
        run_frame("Train", "a", range(0, 10)),
        run_frame("Train", "b", range(0, 10)),       # same window indices, different run
        run_frame("Test", "a", range(0, 10)),        # different split
    )
    sets = build_sequences(g, stats_for(g))
    assert len(sets.table) == 3
    for _, seq in sets.table.iterrows():
        parts = {tuple(w.split("/")[:2]) for w in seq.window_ids}
        assert parts == {(seq.split, seq.run)}


def test_stride_one_and_length_thresholds():
    g9 = run_frame("Train", "a", range(0, 9))
    assert len(build_sequences(g9, stats_for(g9)).table) == 0
    g10 = run_frame("Train", "a", range(0, 10))
    assert len(build_sequences(g10, stats_for(g10)).table) == 1
    g15 = run_frame("Train", "a", range(0, 15))
    sets = build_sequences(g15, stats_for(g15))
    assert [int(x) for x in sets.table["first_window_index"]] == [0, 1, 2, 3, 4, 5]
    for _, seq in sets.table.iterrows():
        idx = window_indices(seq)
        assert idx == list(range(idx[0], idx[0] + SEQ_LEN))


def test_expected_count_hand_values():
    g = run_frame("Train", "a", range(0, 25))
    assert expected_sequence_count(g)[0] == 16           # L = 25 -> 25 - 9
    assert expected_sequence_count(g)[1] == [25]
    empty = pd.DataFrame(columns=g.columns)
    assert expected_sequence_count(empty) == (0, [])


def test_empty_input_gives_empty_outputs():
    empty = pd.DataFrame(columns=run_frame("Train", "a", range(0, 1)).columns)
    sets = build_sequences(empty, np.zeros((0, N_STATS)))
    assert sets.stats.shape == (0, SEQ_LEN, N_STATS)
    assert sets.table.empty and sets.excluded.empty
    assert sets.report["expected_independent"] == 0


# ----------------------------------------------------------------- labels

def test_label_rule_normal_single_and_mixed():
    assert resolve_label(["normal"] * 10) == ("normal", None)
    assert resolve_label(["normal"] * 9 + ["data_replay"]) == ("data_replay", None)
    assert resolve_label(["constant_position_offset"] + ["normal"] * 9) == ("constant_position_offset", None)
    assert resolve_label(["constant_speed_offset"] * 10) == ("constant_speed_offset", None)
    assert resolve_label(["data_replay", "data_replay"]) == ("data_replay", None)
    assert resolve_label(["data_replay", "constant_position_offset"] + ["normal"] * 8) == (
        None, "multiple_attack_types")
    with pytest.raises(ValueError):
        resolve_label([])
    with pytest.raises(ValueError):
        resolve_label(["mystery_attack"])


def test_sequence_labels_and_exclusions_are_reconciled():
    # Windows 0..19 in one run. Window 5 is data_replay, window 9 is constant_position_offset.
    # Sequences starting at 0..5 contain both classes and are excluded; starts 6..10 are kept.
    g = run_frame("Train", "a", range(0, 20), labels={5: "data_replay", 9: "constant_position_offset"})
    sets = build_sequences(g, stats_for(g))
    report = sets.report
    assert report["enumerated"] == 11 == report["expected_independent"]
    assert report["excluded_multiple_attack_types"] == 6
    assert report["kept"] == 5
    assert report["difference_expected_minus_kept"] == 6
    assert set(sets.excluded["exclusion_reason"]) == {"multiple_attack_types"}
    assert sets.excluded["label"].isna().all()
    assert report["kept_label_counts"] == {"constant_position_offset": 4, "normal": 1}
    assert sets.table["label_id"].tolist() == [1, 1, 1, 1, 0]


def test_single_attack_window_labels_a_whole_sequence():
    g = run_frame("Train", "a", range(0, 12), labels={3: "data_replay"})
    sets = build_sequences(g, stats_for(g))
    assert sets.report["kept"] == 3
    assert set(sets.table["label"]) == {"data_replay"}
    assert sets.table["label_id"].unique().tolist() == [3]


# ----------------------------------------------------------------- independent count on random tables

def brute_force_count(df, seq_len=SEQ_LEN):
    """Plain loop, separate from both implementations: walk the rows and cut at every boundary."""
    rows = df.sort_values(["split", "run", "window_index"], kind="stable").to_dict("records")
    lengths, current, prev = [], 0, None
    for r in rows:
        if not r["valid"]:
            lengths.append(current)
            current, prev = 0, None
            continue
        linked = (
            prev is not None
            and prev["split"] == r["split"] and prev["run"] == r["run"]
            and r["window_index"] == prev["window_index"] + 1
            and r["window_start_ns"] - prev["window_start_ns"] <= MAX_TIME_STEP_NS
        )
        if linked:
            current += 1
        else:
            lengths.append(current)
            current = 1
        prev = r
    lengths.append(current)
    return sum(max(length - (seq_len - 1), 0) for length in lengths)


def random_graph_index(seed):
    rng = np.random.default_rng(seed)
    frames = []
    for split in ("Train", "Validation", "Test"):
        for run in ("a", "b"):
            if rng.random() < 0.2:
                continue
            n = int(rng.integers(0, 45))
            indices, invalid, labels, shifts = [], set(), {}, {}
            idx = 0
            for k in range(n):
                if k:
                    idx += 1 + (1 if rng.random() < 0.08 else 0)
                indices.append(idx)
                if rng.random() < 0.1:
                    invalid.add(idx)
                elif rng.random() < 0.05:
                    labels[idx] = "constant_position_offset"
                elif rng.random() < 0.1:
                    labels[idx] = "data_replay"
                if rng.random() < 0.05:
                    shifts[idx] = int(0.6 * WINDOW_NS)
            frame = run_frame(split, run, indices, invalid=invalid, labels=labels)
            frame["window_start_ns"] = frame["window_start_ns"] + frame["window_index"].map(
                lambda i: shifts.get(i, 0))
            frames.append(frame)
    if not frames:
        return run_frame("Train", "a", [])
    return pd.concat(frames, ignore_index=True)


@pytest.mark.parametrize("seed", range(60))
def test_three_counts_agree_on_random_tables(seed):
    g = random_graph_index(seed)
    if g.empty:
        return
    sets = build_sequences(g, stats_for(g))
    brute = brute_force_count(g)
    expected, _ = expected_sequence_count(g)
    assert brute == expected == sets.report["expected_independent"] == sets.report["enumerated"]
    assert sets.report["kept"] + sets.report["excluded_multiple_attack_types"] == brute
    assert sets.report["difference_expected_minus_kept"] == sets.report["excluded_multiple_attack_types"]
    assert all(sets.report["checks"].values())


# ----------------------------------------------------------------- alignment and shapes

def test_kept_statistics_follow_their_windows_when_input_is_shuffled():
    g = combine(run_frame("Train", "a", range(0, 15), labels={4: "data_replay"}),
                run_frame("Validation", "a", range(0, 12)))
    stats = stats_for(g)
    perm = np.random.default_rng(5).permutation(len(g))
    shuffled, shuffled_stats = g.iloc[perm].reset_index(drop=True), stats[perm]
    sets = build_sequences(shuffled, shuffled_stats)
    ids = shuffled["window_id"].to_numpy()
    for k, seq in sets.table.reset_index(drop=True).iterrows():
        positions = [int(np.flatnonzero(ids == w)[0]) for w in seq.window_ids]
        np.testing.assert_array_equal(sets.stats[k], shuffled_stats[positions])


def test_every_sequence_lists_source_window_ids_that_exist_and_are_valid():
    g = run_frame("Train", "a", range(0, 30), invalid={12, 25})
    sets = build_sequences(g, stats_for(g))
    valid_ids = set(g.loc[g["valid"], "window_id"])
    for ids in sets.table["window_ids"]:
        assert len(ids) == SEQ_LEN and set(ids) <= valid_ids
    assert sets.stats.shape == (len(sets.table), SEQ_LEN, N_STATS)


def test_assemble_inputs_places_gat_block_first_and_checks_shapes():
    stats = np.arange(2 * SEQ_LEN * N_STATS, dtype=float).reshape(2, SEQ_LEN, N_STATS)
    gat = np.full((2, SEQ_LEN, 64), -1.0)
    out = assemble_inputs(stats, gat)
    assert out.shape == (2, SEQ_LEN, 98)
    np.testing.assert_array_equal(out[:, :, :64], gat)
    np.testing.assert_array_equal(out[:, :, 64:], stats)
    with pytest.raises(ValueError):
        assemble_inputs(stats[:, :9], gat)
    with pytest.raises(ValueError):
        assemble_inputs(stats, gat[:1])
