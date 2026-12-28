# Neural Models - training notes (replication stage)

Sources: paper = Zhang et al. (2026), PLOS ONE 21(11): e0362960. code = authors' MATLAB on Zenodo 10.5281/zenodo.23688692
(`1Experiments.m`, `gatEmbed.m`; supplied in the team archive). Where the two differ, both are listed. Nothing here is called
"paper-prescribed" unless the paper text says it.

## Settings and where each comes from
| Item | Value used | Source |
|---|---|---|
| Node projection | Linear 8 -> 64, no bias, Glorot-uniform init, ELU | paper Eq. 7; code (`p.W`, no bias) |
| GAT layers / heads | 1 layer, 1 head | code (paper: not stated) |
| Attention score | LeakyReLU slope 0.2 of (a_dst.H_i + a_src.H_j); softmax over senders on A (self-loops included); +1e-8 in denominators | paper Eq. 8-9; slope and form from code |
| Pooling | softmax over nodes of pool . H2_i, weighted sum | paper Eq. 11-12; code |
| Temporary GAT head | one linear layer, 4 classes, discarded after training | paper Sec. 2.5; code |
| GAT optimizer | Adam, ONE GRAPH PER UPDATE, keep the epoch with lowest mean Validation loss | code |
| GAT lr / epochs | code preset: 1e-3 / 8 (1Experiments.m; 2Experiments.m uses 3 epochs). paper preset: 5e-3 / 25 | code vs paper table. **They disagree.** The paper values were read earlier from the table and are not re-verified. |
| Embedding scaler | per-column z-score over Train graphs, std ddof 1, std < 1e-6 -> 1; applied to Validation/Test unchanged | code (fit over all 98 columns = same as scaling 64 and 34 separately) |
| Statistics in the 98-D vector | Graph Construction's already-scaled 34, used as delivered; no extra 98-D scaler | code; checked: Graph Construction's scaled values equal raw + its scaler (difference 0.0) |
| BiLSTM | LSTM 98 -> 64 per direction; 128-D = final forward state + final backward state | paper Sec. 2.3 Eq. 16-18; code (`bilstmLayer(64,'OutputMode','last')`) |
| Dropout | 0.2 after the BiLSTM, before the 4-class head; the 128-D embedding is taken BEFORE the dropout | code (`activations(net, seq, 'bilstm')`); paper gives 0.20, not where |
| BiLSTM training | Adam lr 1e-3, batch 32, max 15 epochs, validation every 50 iterations, patience 4, shuffle every epoch, keep the LAST iteration's weights | code (`standaloneOptions`); paper: 15 epochs, batch 32, dropout 0.20 |
| Seeds | 2022 here; the authors ran 2022-2031 | code |

Differences that remain: PyTorch and MATLAB initialize the LSTM differently; MATLAB's early-stopping schedule is imitated, not
copied; the GAT is exactly the MATLAB formula (tested against a plain per-graph reference to 2e-5).

## Observations from the first real-data run (seed 2022, audit convention) - READ BEFORE TRUSTING ANY NUMBER
1. **The temporary GAT head learns almost nothing.** Validation accuracy 54.9% for every epoch, which is the share of Normal
   graphs; Validation loss about 1.20 against 1.18 for always predicting the class priors. Same behaviour with the paper preset.
   The GAT math is verified, so this is the data: one graph has few nodes and a single linear projection sees little difference
   between classes.
2. **The temporary BiLSTM head is weak.** Early stop after 550 iterations; head accuracy 66.9% Train, 51.1% Validation.
   With the paper preset (lr 5e-3, 25 epochs) the GAT head is equally flat (Validation 54.9%, loss 1.20-1.26), and its BiLSTM
   stage stops after 550 iterations at 64.3% Train / 50.0% Validation head accuracy.
   Without early stopping (15 epochs, code preset GAT) the BiLSTM head reaches 87.1% on Train but only 55.5% on Validation, with
   Validation loss rising from 1.16 to 1.85: it memorizes Train. Train and Validation come from different single runs per
   scenario, and stride-1 sequences overlap, so run-specific patterns are easy to memorize and do not transfer.
3. **Quick sanity check (not Mostafa's result, not the approved descriptors):** bagged trees (150) on Validation sequences:
   128-D embeddings alone 48.3% (about chance; Validation is 47% Normal), 170 physical descriptors alone 58.0% (macro-F1 0.48).
   The paper reports 95.78% for the physical-only trees on its balanced test set.
4. **Likely reason, to confirm with the Team Leader:** our data is the full official runs, not the authors' curated CSVs. The paper's
   splits have 51,876 / 23,296 / 22,978 messages; ours have 150,804 / 71,908 / 177,036 across the four scenarios. Its test set is
   balanced (220 sequences per class), ours has 17,528 Test sequences at 53% Normal. In Train attack windows only 34% of the messages
   are attacker messages (median 2 of 6), so window statistics are diluted. How the authors selected messages and sequences is not
   in the archive.

## Open items
- GAT lr/epochs: code (1e-3, 8) or paper table (5e-3, 25)? Both are runnable with `--preset`.
- Data curation: replicate the authors' selection, or report results on the full official runs and say so.
- Window convention: floored is the approved production convention; audit is retained only for legacy comparison.
- Node key is still the working contract, not signed off.
- The temporary-head results are diagnostics only; the replication result is Mostafa's final Test run.

## Update (Dec 26): BiLSTM with consistency inputs - pre-registered before running
Finding (see improve_results): per-sender consistency features raise Validation accuracy of the trees from 60% to 87%; the old BiLSTM
embedding (98-D inputs) adds nothing (86.2% fused vs 87.3% without it; 51% alone).
R1 (this entry): BiLSTM input per window = [64 GAT (Train z-score) | 34 Graph Construction statistics | 29 consistency features (sign*log1p, then Train z-score,
ddof 1)] = 127-D. GAT embeddings reused unchanged (runs/gat_code_2022). BiLSTM settings, seed 2022 and early stopping exactly as before
(code preset). Output runs/bilstm_consistency_2022.
Evaluation: Train -> Validation only. Trees (authors' settings, leaf tuned on Validation, 3 seeds) on
  (a) 170 + 87 consistency (reference, no embedding)   (b) (a) + old 128-D embedding   (c) (a) + new 128-D embedding   (d) new embedding alone.
R1 counts as helpful only if (c) beats (a) by more than the seed spread; otherwise it is reported as no gain.
Not tried yet (would be R2, appended here if run): per-sender consistency as extra GAT node features.

### R1 result (Validation only, Test untouched; logs: improve/eval_r1.log, runs/bilstm_consistency_2022/bilstm_log.json)
Temporary BiLSTM head, Validation accuracy: 51.1% (98-D inputs) -> 77.0% (127-D inputs). The BiLSTM now learns from the sequences.
Trees (authors' settings, leaf tuned on Validation, 3 seeds):
| Feature set | Validation acc | recall N / CPO / CSO / Replay |
|---|---|---|
| (a) 170 + 87 consistency, no embedding | 87.3% (sd 0.1) | .99 / .56 / .81 / .99 |
| (b) (a) + old 128-D embedding | 86.2% | .98 / .56 / .78 / .99 |
| (c) (a) + new 128-D embedding | 86.5% (sd 0.3) | .97 / .53 / .85 / .98 |
| (d) new embedding alone | 77.3% | .88 / .28 / .85 / .97 |
Verdict by the rule above: R1 does NOT help the final trees (c is below a). The new embedding is a real model of the sequences (d), but it
carries the same information the explicit consistency features already give the trees. Reported as no gain. The remaining weak class
is constant position offset (~55% recall in every row); no embedding changed that.
