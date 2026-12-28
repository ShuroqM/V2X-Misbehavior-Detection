# Classification → Graph Construction: feature handoff v2 (5 Dec 2026). Replaces v1.

Source: authors' MATLAB code (https://zenodo.org/records/23688692). Details: `feature_spec.md`.

## Eight variables, in order
position_x, position_y, speed_x, speed_y, acceleration_x, acceleration_y, heading, distance

Names and order are confirmed. The raw-JSON conversion is partly ours, because their CSV-building code was not released:
- position = sender.pos x, y; heading = sender.hed (degrees)
- speed_x/y = spd·sin(hed), spd·cos(hed); same for acceleration with acl  (reconstruction; heading convention matches displacement on Validation data, see `real_data_check.md`)
- distance = 2-D Euclidean sender.pos to receiver.pos
Use `physical_features.physical_matrix(role2_table)` or `physical_vector(message)`.

## Build rules (from their code)
1. Drop sender = receiver rows. Standardize the 8 variables on Train messages (sample std).
2. All nodes start at the window mean; each sender is overwritten by its last row in time order.
3. A[receiver, sender] = 1, plus self-loops. For PyG, edge_index is [source = sender, target = receiver]; check this against your A.
4. 34 stats: mean×8, std×8 (ddof 1, 0 for one row), min×8, max×8, ln(1+M), non-self edges/(N(N−1)).
   Over **message rows**, not nodes, using standardized values.
5. Standardize [64 GAT | 34 stats] again on Train graphs before building sequences.
6. Sequences: length 10, stride 1, break when time step > 1.5 s.

Test your extractor against `tests/graph_stats_fixture.json` (v1 fixture is obsolete).

## For Data Preparation
Their t0 is floor(min timestamp) per scenario and split. Compare it with both of your window conventions.
