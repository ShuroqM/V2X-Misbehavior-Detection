# Data Preparation – Week 1 Validation Summary

## Objective

Implement a reusable data loader and one-second windowing module for the VeReMi NextGen Highway 2 AM Data Replay subset.

## 1. Dataset Validation

| Split | JSON Files | Observations | Normal Labels | Attack Labels |
|---|---:|---:|---:|---:|
| Train | 482 | 37,701 | 31,160 | 6,541 |
| Validation | 152 | 17,977 | 14,765 | 3,212 |
| Test | 476 | 44,259 | 35,516 | 8,743 |
| Total | 1,110 | 99,937 | 81,441 | 18,496 |

All observation counts match the existing audit report.

## 2. Data Loader Results

- Successfully processed all three dataset partitions.
- Generated normalized tables containing 39 columns.
- Parsed position and position-noise vectors into separate numeric components.
- Preserved all receiver-log observations.
- Preserved sender and receiver state fields.
- Validated timestamps as int64 nanoseconds.
- Verified that reception timestamps do not precede transmission timestamps.
- Verified reception timestamp ordering within receiver logs.
- Exported all three partitions to Parquet.
- Passed Parquet round-trip equality verification for all partitions.

## 3. Windowing Methodology

Two non-overlapping one-second windowing conventions were implemented.

**Audit Convention**

The minimum observed reception timestamp within each split/run is used as the reference time.

**Scenario-Clock Convention (Provisional)**

Inferred scenario starting times are used as reference timestamps.

| Split | Audit Reference (ns) | Provisional Scenario Reference (ns) |
|---|---:|---:|
| Train | 3601262160543 | 3600000000000 |
| Validation | 12600318553476 | 12600000000000 |
| Test | 7201095409339 | 7200000000000 |

Window index calculation:

window_index = (rcvTime - reference_ns) // 1000000000

The window start is inclusive and the window end is exclusive.

The scenario-clock reference values were inferred from the observed timestamp ranges and nominal partition durations. Their exact correspondence to the reference paper remains subject to source verification.

## 4. Audit Windowing Results

| Split | Observations | Windows | Valid Windows | Gaps | Replay Windows |
|---|---:|---:|---:|---:|---:|
| Train | 37,701 | 5,831 | 5,831 | 120 | 2,219 |
| Validation | 17,977 | 1,581 | 1,581 | 15 | 830 |
| Test | 44,259 | 5,188 | 5,188 | 99 | 2,345 |
| Total | 99,937 | 12,600 | 12,600 | 234 | 5,394 |

All audit counts match the existing data-validation report.

## 5. Provisional Scenario-Clock Results

| Split | Observations | Windows | Valid Windows | Gaps | Replay Windows |
|---|---:|---:|---:|---:|---:|
| Train | 37,701 | 5,783 | 5,783 | 123 | 2,221 |
| Validation | 17,977 | 1,575 | 1,575 | 15 | 830 |
| Test | 44,259 | 5,161 | 5,161 | 101 | 2,344 |
| Total | 99,937 | 12,519 | 12,519 | 239 | 5,395 |

## 6. Comparison

| Metric | Audit | Provisional Scenario Clock | Difference |
|---|---:|---:|---:|
| Observations | 99,937 | 99,937 | 0 |
| Windows | 12,600 | 12,519 | -81 |
| Valid Windows | 12,600 | 12,519 | -81 |
| Gaps | 234 | 239 | +5 |
| Replay Windows | 5,394 | 5,395 | +1 |
| Normal Windows | 7,206 | 7,124 | -82 |

The differences result from changing the window reference time and consequently assigning some observations to different windows. No observations were lost.

The reported graph validity is an exploratory structural check using sender and receiver reference identities, rather than validation of the final graph implementation.

## 7. Testing Results

| Test | Status |
|---|---|
| Timestamp integer validation | PASSED |
| Non-negative message age | PASSED |
| Parquet round-trip verification | PASSED |
| Observation preservation | PASSED |
| Window boundary handling | PASSED |
| Window label calculation | PASSED |
| Gap detection | PASSED |
| Audit windowing | PASSED |
| Explicit-reference windowing | PASSED |
| Split and run isolation | PASSED |
| Audit count reproduction | PASSED |

## 8. Limitations and Open Questions

- Exact official scenario reference timestamps require confirmation.
- The current subset contains Normal and Data Replay labels only.
- Structural validity does not establish final model performance.
- The graph node identity mapping must be finalized with Graph Construction.
- No model training was performed during this task.

## 9. Conclusion

The data loader and both windowing implementations were successfully executed on the selected subset. All 99,937 message observations were preserved, and the existing audit results were reproduced exactly.

The processed datasets and window tables are ready for the next graph-construction stage, with the scenario-clock configuration explicitly marked as provisional.