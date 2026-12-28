"""Neural Models - BiLSTM prototype and per-window fusion.

Shape contract (from the team guide):
  GAT graph embedding [64] + 34 graph statistics = 98-D window vector
  10 windows [B, 10, 98] -> BiLSTM (64 units per direction) -> [B, 128]

Source-backed: 64 hidden units per direction, input 98-D, sequence of 10
windows, 128-D output, dropout 0.20 (paper, Table 4 / text; verify and cite).

Confirmed in the paper (Sec. 2.3, Eq. 16-18): the 128-D vector is the final forward
hidden state concatenated with the final backward hidden state, no pooling.

OPEN QUESTIONS (provisional here):
  - where the 0.20 dropout is applied. Here: on the 128-D output.
"""
import torch
import torch.nn as nn

WINDOW_DIM = 98        # 64 (GAT) + 34 (graph statistics)
SEQ_LEN = 10
HIDDEN = 64
GRAPH_STATS = 34


def fuse_window(graph_emb: torch.Tensor, graph_stats: torch.Tensor) -> torch.Tensor:
    """[..., 64] + [..., 34] -> [..., 98]."""
    if graph_emb.size(-1) != 64 or graph_stats.size(-1) != GRAPH_STATS:
        raise ValueError(f"expected 64 + {GRAPH_STATS}, got "
                         f"{graph_emb.size(-1)} + {graph_stats.size(-1)}")
    return torch.cat([graph_emb, graph_stats], dim=-1)


class SequenceEncoder(nn.Module):
    """BiLSTM over a sequence of window vectors. batch_first=True."""

    def __init__(self, in_dim: int = WINDOW_DIM, hidden: int = HIDDEN,
                 seq_len: int = SEQ_LEN, dropout: float = 0.20):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.in_dim, self.seq_len, self.out_dim = in_dim, seq_len, 2 * hidden

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1:] != (self.seq_len, self.in_dim):
            raise ValueError(f"x must be [batch, {self.seq_len}, {self.in_dim}], "
                             f"got {tuple(x.shape)}")
        _, (h_n, _) = self.lstm(x)               # h_n: [2, batch, hidden] (fwd, bwd)
        emb = torch.cat([h_n[0], h_n[1]], dim=1)  # [batch, 128]
        return self.drop(emb)
