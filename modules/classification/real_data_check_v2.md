# Classification check on Data Preparation's Validation exports, round 2 (15 Dec 2026)

Inputs: validation.parquet, validation_audit_messages/windows.parquet, validation_paper_messages/windows.parquet.
New compared with the 5 Dec check: the paper window mode is now in the files.
No scaler or model was fitted for results. The Moaz-pipeline run below used a scaler fitted on Validation
with the split relabelled in memory, only to test plumbing. Those numbers are not results.

| Check | audit | paper |
|---|---|---|
| Messages (same rows as validation.parquet) | 17,977 | 17,977 |
| Windows / valid | 1,581 / 1,581 | 1,575 / 1,575 |
| Gaps before a window | 15 | 15 |
| Self-messages, non-finite physical features | 0, 0 | 0, 0 |
| Windows without messages | 0 | 0 |
| Per-window message / node / edge count mismatches | 0 / 0 / 0 | 0 / 0 / 0 |
| Window label vs attacker mismatches | 0 | 0 |
| Window labels | 830 Data Replay, 751 Normal | 830 Data Replay, 745 Normal |
| Ten-window sequences (my independent count) | 1,452 | 1,447 |
| Moaz's build_sequences: graphs, kept, expected | 1,581, 1,452, 1,452 | 1,575, 1,447, 1,447 |
| Moaz's sequence labels (normal / data replay), excluded | 536 / 916, 0 | 533 / 914, 0 |
| Sequence statistics [K,10,34] finite; my 170-D output finite | yes | yes |

Heading convention re-checked: 118 senders with more than 10 benign messages, median of per-sender median cosines 0.9987, lowest 0.985.
This matches the 5 Dec result and confirms the geometry only, not how the authors built their CSVs.

## Notes
- The paper mode gives 1,575 windows and 1,447 sequences, exactly what I predicted on 5 Dec for the floored origin. Which mode is the team's choice, for the Team Leader.
- Only the Validation split of the Data Replay subset is here. There is no Train, so no real scaler, no trained model and no Test.
- Data Replay and Normal only (two classes). Constant position/speed offset are not in these files.
- Moaz's scaler refuses to fit on non-Train data, which is the right guard.
