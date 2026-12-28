# Data Loader Schema

## 1. Dataset Overview

- Dataset: VeReMi NextGen
- Scenario: Highway 2 AM
- Attack Type: Data Replay
- Total JSON files: 1,110
- Total message observations: 99,937
- Total normalized columns: 39
- Storage format: Apache Parquet

## 2. General Fields

| Column | Data Type | Description |
|---|---|---|
| split | String | Train, Validation or Test |
| run | String | Relative simulation folder |
| receiver_file | String | Relative source JSON path |
| receiver_id | String | Receiver identity extracted from filename |
| source_row | int64 | Original message index |
| sender_id | String | Internal transmitter identifier |
| sender_alias | int64 | Transmitted pseudonym |
| messageID | int64 | Message identifier |
| attacker | int64 | Binary message label |
| sendTime | int64 | Transmission timestamp in nanoseconds |
| rcvTime | int64 | Reception timestamp in nanoseconds |
| message_age_ns | int64 | Reception time minus transmission time |

## 3. Sender Fields

| Column | Data Type | JSON Source |
|---|---|---|
| sender_pos_x | float64 | sender.pos |
| sender_pos_y | float64 | sender.pos |
| sender_pos_z | float64 | sender.pos |
| sender_pos_noise_x | float64 | sender.pos_noise |
| sender_pos_noise_y | float64 | sender.pos_noise |
| sender_pos_noise_z | float64 | sender.pos_noise |
| sender_spd | float64 | sender.spd |
| sender_spd_noise | float64 | sender.spd_noise |
| sender_acl | float64 | sender.acl |
| sender_acl_noise | float64 | sender.acl_noise |
| sender_hed | float64 | sender.hed |
| sender_hed_noise | float64 | sender.hed_noise |
| sender_driversProfile | String | sender.driversProfile |
| sender_distance_to_road_edge | float64 | sender.distance_to_road_edge |

## 4. Receiver Fields

| Column | Data Type | JSON Source |
|---|---|---|
| receiver_pos_x | float64 | receiver.pos |
| receiver_pos_y | float64 | receiver.pos |
| receiver_pos_z | float64 | receiver.pos |
| receiver_pos_noise_x | float64 | receiver.pos_noise |
| receiver_pos_noise_y | float64 | receiver.pos_noise |
| receiver_pos_noise_z | float64 | receiver.pos_noise |
| receiver_spd | float64 | receiver.spd |
| receiver_spd_noise | float64 | receiver.spd_noise |
| receiver_acl | float64 | receiver.acl |
| receiver_acl_noise | float64 | receiver.acl_noise |
| receiver_hed | float64 | receiver.hed |
| receiver_hed_noise | float64 | receiver.hed_noise |
| receiver_driversProfile | String | receiver.driversProfile |

## 5. Window Metadata

Each window table contains the following fields:

- split
- run
- mode
- window_id
- window_index
- reference_ns
- window_start_ns
- window_end_ns
- message_count
- node_count
- edge_count
- label
- valid
- gap_before

Observation membership is preserved through window_id in the corresponding windowed message table.

Windows use half-open time intervals with a duration of 1,000,000,000 nanoseconds.

## 6. Data Integrity and Leakage Prevention

- All receiver-log observations are preserved.
- Repeated broadcasts across different receiver files are not removed.
- Timestamps are stored as int64 nanoseconds without floating-point conversion.
- Train, Validation and Test remain separate.
- sender_id, sender_alias, messageID and attacker must not be used as predictive model features.
- Identifiers are retained for graph bookkeeping, traceability and evaluation only.
- The normalized tables are intermediate data tables, not model-ready feature matrices.
- The final eight physical input features must follow the specification provided by Classification.
- Graph node identity mapping must be agreed with Graph Construction.

## 7. Loader Interface

The load_split(split) function returns a normalized pandas DataFrame for the requested partition.

The create_windows(df, mode, reference_ns) function returns the windowed observations and the corresponding window metadata table.

## 8. Output Format

Separate Parquet files are provided for Train, Validation and Test, together with windowed observation tables for both windowing conventions.