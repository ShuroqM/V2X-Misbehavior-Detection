# Role 6 - training_notes.md

Source: Zhang, Wang, Wang, Zheng (2026), PLOS ONE 21(11): e0362960,
https://doi.org/10.1371/journal.pone.0362960 (PMC13773518).
Section/equation numbers below come from the open-access text. VERIFY each one against the
paper before the team review. The page text I could read cut off partway through Sec. 2.5;
items from later in the paper (Table 4) were read in an earlier pass and are marked.

## Staged training procedure
1. **Node projection.** Node features are projected to 64-D: ELU(W X_t), W trainable.
   [Sec. 2.2, Eq. 7]
2. **GAT attention.** LeakyReLU attention scores over recorded links plus self-loops, normalised
   per neighbourhood. [Sec. 2.2, Eq. 8-9]
3. **Attention pooling.** Node outputs are pooled with softmax weights from a trainable vector p
   into one graph vector g_t (64-D). [Sec. 2.2, Eq. 11-12]
4. **Auxiliary head, then removed.** A temporary Softmax layer is trained together with the GAT for
   graph classification, then removed; the 64-D graph vectors are kept. The linear Softmax head of
   Sec. 2.4 is an alternative that was not used. [Sec. 2.5, GAT loss after Eq. 78]
5. **Per-window vector.** 64-D GAT embedding + 34 graph statistics = 98-D. [Sec. 2.4, Eq. 20]
6. **BiLSTM.** 64 hidden units per direction over 10 windows. The 128-D sequence embedding is the
   concatenation of the final forward and the final backward hidden state; no pooling.
   [Sec. 2.3, Eq. 16-18]
7. **Temporal physical branch.** Five descriptors per channel over the 10 windows (mean, std,
   min, max, final value) x 34 channels = 170. [Sec. 2.4, Eq. 19]  (Role 4 owns the verification.)
8. **Bagged Trees.** 128 + 170 = 298 features; bootstrap-aggregated trees, Gini impurity, uniform
   class prior 0.25, minimum leaf size and variables per split tuned on validation.
   [Sec. 2.4, Eq. 22-26]
9. **Hyperparameters (read earlier, Table 4 and text - re-check the table).** GAT: Adam, lr 0.005,
   25 epochs. BiLSTM: Adam, 15 epochs, batch size 32, dropout 0.20, BiLSTM learning rate not stated.
   Bagged trees: 800 trees, candidate leaf sizes 1/3/5/10/20, selected 1.

## Choices in my prototype and what the source says
| Item | Prototype | Source status |
|---|---|---|
| Node projection | Linear(8,64) + ELU | matches Eq. 7 (my Linear has a bias; paper's W may not) |
| GAT layers / heads | 1 layer, 1 head | NOT stated (open) |
| LeakyReLU slope | 0.2 | NOT stated (open) |
| Pooling | softmax over a linear score | matches Eq. 11-12 in form; a constant bias does not change a softmax |
| 128-D BiLSTM vector | final forward + final backward hidden state | CONFIRMED, Eq. 18 |
| Dropout 0.20 placement | on the 128-D output | NOT stated where (open) |
| Number of trees | n/a (Role 4) | 800 per Table 4 |

## Open questions
- GAT layers, heads and LeakyReLU slope are not stated in the text I read. Check the authors' code
  (Zenodo 23688692).
- Where the 0.20 dropout is applied, and the BiLSTM learning rate.
- Whether the real implementation uses PyTorch Geometric (the paper text does not say).

## Environment record
Python 3.12.1, torch 2.2.2, numpy 1.26.4, torch_geometric 2.8.1, macOS x86_64 (Intel build; MPS
reported available but not used). See env_report.txt and requirements.lock.txt.
All 10 tests in test_shapes.py pass, including the optional PyG encoder.

## Blockers
None. (First attempt used a placeholder folder path; fixed. NumPy had to be pinned below 2 for
torch 2.2.2.)
