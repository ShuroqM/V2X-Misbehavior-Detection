# Proposal for the Team Leader: the five temporal descriptors (170-D)

From Mostafa. This is a proposal. Nothing here is approved until you say so, and
`descriptor_contract.json` stays at status "proposed" until then.

## What I propose

Five descriptors, computed per channel over the ten 34-D windows of one sequence, in this order:

1. mean
2. std (sample, ddof = 1)
3. min
4. max
5. last (the 10th window, the most recent one)

Output is 5 x 34 = 170 values, laid out in blocks: `index = descriptor * 34 + channel`.
Window 0 is the oldest. Names are `seq_mean__...`, `seq_std__...` and so on, see `feature_names.py`.

## Evidence

| Source | What it shows | How sure I am |
|---|---|---|
| Paper, Sec. 2.4 (read from the PMC text) | the five-statistic sequence summary that gives 5 x 34 = 170 | read from extracts, not the PDF tables |
| Authors' code, `sequenceSummaryStandalone` in `1Experiments.m` and `2Experiments.m` | mean, std(X,0,2), min, max, last column, concatenated in that order | read, not run (no MATLAB here) |
| Our arithmetic | 5 x 34 = 170 and 128 + 170 = 298, matching the pipeline description | checked in code |

`std(X,0,2)` in MATLAB is the sample standard deviation, which is why I use ddof = 1.
The code takes the summary on the 34 statistics after the window scaling, see question 2.

## What I could not confirm
- The order in the paper text and in the code agree as far as I read them, but I have not seen the authors' result files for this step, so I cannot prove the order against a stored feature matrix.
- Whether the paper wants ddof = 0 or 1 is not stated in the text I read. The code says 1.

## Decisions I need from you
1. Approve the five descriptors, their order and ddof = 1 (or tell me what to change).
2. Second scaling of the 34 statistics. The authors' code standardizes all 98 window columns on Train graphs before building sequences, so the 34 statistics get scaled a second time. The task sheet says an extra 98-D scaler needs your approval. Moaz's pipeline already applies it by default (`StatScaler`, fitted on valid Train graphs, floor 1e-6), so his `sequence_stats_34.npz` is the scaled version and my descriptors are computed on it as delivered. If you decide against the second scaling, he has to change his output, not me. If you approve it, it must be fitted on Train only and one person must own it, so Mariam and I do not each do it. My code can do it with `stats_scaling = "train_fit"`.
3. Tree settings. The paper says 800 trees and leaf size from {1,3,5,10,20}. The released scripts use 150 and 500 trees. I follow the paper (800, validation-selected leaf size). Please confirm.
4. Final fit. The authors refit on Train + Validation. Our rule is Train only, so I keep Train only. Please confirm.
