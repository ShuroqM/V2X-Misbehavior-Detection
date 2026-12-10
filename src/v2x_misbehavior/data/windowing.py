from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "processed"

SPLITS = ["Train", "Validation", "Test"]
WINDOW_NS = 1_000_000_000

SCENARIO_REFERENCE_NS = {
    "Train": 3600 * WINDOW_NS,
    "Validation": 12600 * WINDOW_NS,
    "Test": 7200 * WINDOW_NS
}


def create_windows(df, mode="audit", reference_ns=None):

    df = df.copy()
    observations = []
    windows = []

    for (split, run), group in df.groupby(["split", "run"]):

        group = group.copy()

        if mode == "audit":
            t0 = int(group["rcvTime"].min())

        elif mode == "paper":
            if type(reference_ns) is not int:
                raise ValueError("Scenario reference time is required")

            t0 = reference_ns

        else:
            raise ValueError("Invalid windowing mode")

        group["window_index"] = (
            (group["rcvTime"] - t0) // WINDOW_NS
        ).astype("int64")

        group["window_mode"] = mode

        group["window_id"] = (
            split + "/" + run + "/" + mode + "/"
            + group["window_index"].astype(str)
        )

        previous_index = None

        for index, window in group.groupby(
            "window_index", sort=True
        ):

            nodes = set(window["sender_id"]) | set(
                window["receiver_id"]
            )

            edges = window[
                ["sender_id", "receiver_id"]
            ].drop_duplicates()

            valid = len(nodes) >= 2 and len(edges) >= 1

            label = (
                "Data Replay"
                if window["attacker"].eq(1).any()
                else "Normal"
            )

            gap_before = (
                previous_index is not None
                and index > previous_index + 1
            )

            windows.append({
                "split": split,
                "run": run,
                "mode": mode,
                "window_id": window["window_id"].iloc[0],
                "window_index": index,
                "reference_ns": t0,
                "window_start_ns": t0 + index * WINDOW_NS,
                "window_end_ns": t0 + (index + 1) * WINDOW_NS,
                "message_count": len(window),
                "node_count": len(nodes),
                "edge_count": len(edges),
                "label": label,
                "valid": valid,
                "gap_before": gap_before
            })

            previous_index = index

        observations.append(group)

    return (
        pd.concat(observations, ignore_index=True),
        pd.DataFrame(windows)
    )


if __name__ == "__main__":

    summaries = []

    for split in SPLITS:

        df = pd.read_parquet(
            PROCESSED / f"{split.lower()}.parquet"
        )

        for mode in ["audit", "paper"]:

            observations, windows = create_windows(
                df,
                mode=mode,
                reference_ns=SCENARIO_REFERENCE_NS[split]
            )

            assert len(observations) == len(df)
            assert windows["message_count"].sum() == len(df)
            assert windows["window_id"].is_unique

            assert observations["window_index"].ge(0).all()

            observations.to_parquet(
                PROCESSED /
                f"{split.lower()}_{mode}_messages.parquet",
                index=False
            )

            windows.to_parquet(
                PROCESSED /
                f"{split.lower()}_{mode}_windows.parquet",
                index=False
            )

            summary = {
                "split": split,
                "mode": mode,
                "reference_ns": windows["reference_ns"].iloc[0],
                "observations": len(observations),
                "windows": len(windows),
                "valid_windows": int(windows["valid"].sum()),
                "gaps": int(windows["gap_before"].sum()),
                "replay_windows": int(
                    windows["label"].eq("Data Replay").sum()
                )
            }

            summaries.append(summary)

    summary_df = pd.DataFrame(summaries)

    summary_df.to_csv(
        PROCESSED / "window_comparison.csv",
        index=False
    )

    print("\nWINDOWING COMPARISON")
    print(summary_df.to_string(index=False))