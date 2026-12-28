# Classification check on Data Preparation's Validation export (5 Dec 2026)

Inputs: `validation_audit_messages.parquet`, `validation_audit_windows.parquet`. No scaler or model was fitted.
Pyarrow was unavailable, so files were read with a temporary custom reader; row counts and the
int/float column min/max statistics stored in the files matched.

## Data Preparation export
| Check | Result |
|---|---|
| Observations / receiver files | 17,977 / 152 (matches task sheet and audit) |
| Windows / replay windows / gaps | 1,581 / 830 / 15 (matches) |
| Per-window message, node, edge counts (self-loops excluded) | 0 mismatches |
| Window label vs `attacker`; window_index vs min-rcvTime origin | 0 mismatches |
| Self-messages; non-zero z | 0; 0 (2-D and 3-D distance are identical here) |

## Heading convention (speed/acceleration split)
Unique benign transmissions, consecutive per sender, gap <= 1.5 s, displacement >= 1 m: 5,122 pairs, 131 senders.

| Convention | Median cosine with displacement | Share > 0.9 |
|---|---|---|
| x = sin(hed), y = cos(hed) | 0.9986 | 98.0% |
| x = cos, y = sin | 0.0038 | 3.2% |
| x = -sin, y = cos | 0.585 | 40.4% |
| x = sin, y = -cos | -0.585 | 29.6% |

Chosen convention: median angle 3.0 degrees (95th percentile 19.0); displacement / (speed x time) median 1.004;
all 118 senders with more than 10 messages have median cosine >= 0.985.
This confirms the geometry of this dataset. It does not show how the authors built their CSVs.
Acceleration uses the same split because `acl` is longitudinal; displacement does not test it separately.

## Feature pipeline
- `physical_matrix`: 17,977 x 8, all finite.
- Smoke test: 1,452 ten-window sequences (equals sum of max(L-9,0) over 16 segments) -> [1452, 170], all finite.
  The 34 statistics were computed by a temporary script, unscaled. Not a result, and not Graph Construction's extractor.

## For Data Preparation: window origin
| Origin | Windows | Gaps | Sequences |
|---|---|---|---|
| Audit (minimum rcvTime), as exported | 1,581 | 15 | 1,452 |
| Authors' code style (minimum time floored to whole second), rcvTime or sendTime | 1,575 | 15 | 1,447 |

13,026 of 17,977 rows get a different window index under the floored origin.
The paper's scenario-clock mode was not in these files.
