\# Role 5 - Final Evaluation Protocol



\## Configuration

\- Dataset: VeReMi NextGen

\- Scenario: Highway 2 AM

\- Attack type: Data Replay

\- Windowing convention: Audit

\- Window duration: 1 second

\- Attribution target: sender\_alias

\- Random seed: 42



\## Attribution Methods

\- Primary: Time-aware centralized candidate set

\- Secondary: Deterministic single selection

\- Comparison: Local attribution

\- Decision time: End of current window

\- Future windows: Not allowed



\## Evaluation Metrics

\- Primary: Macro Precision, Recall, F1 and Exact Match

&#x20; over attack windows.

\- Secondary: Micro metrics across all windows.

\- Report normal-window false attribution separately.

\- Random-one is an attack-conditioned baseline.

\- Random-k is an oracle baseline.



\## Test Protocol

\- No parameter tuning using Test results.

\- Previous Test exposure must be disclosed.

\- 43 Test transmissions were examined in the pilot.

\- Existing Test results must not be described as blind

&#x20; or completely unseen evaluation.

\- Prefer a new independent held-out run if available.

\- Keep Test disabled until the protocol is approved.



\## Status

\- Development completed.

\- 22 unit tests passed.

\- Audit selected for Role 5.

\- Team approval and final configuration freeze pending.

