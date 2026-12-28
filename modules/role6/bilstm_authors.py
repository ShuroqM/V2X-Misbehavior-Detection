"""BiLSTM sequence encoder written to match the authors' MATLAB network:
    sequenceInput(98) -> bilstmLayer(64, 'last') -> dropout 0.2 -> fullyConnected(4) -> softmax
The 128-D embedding handed to the trees is the output of the bilstm layer BEFORE the dropout
(`activations(net, seq, 'bilstm')`). Here: final forward hidden state and final backward hidden
state, concatenated (paper Sec. 2.3, Eq. 16-18). Dropout and the 4-class head exist only for training.
"""
import torch
import torch.nn as nn


class SequenceEncoder(nn.Module):
    def __init__(self, in_dim=98, hidden=64):
        super().__init__()
        self.in_dim = in_dim
        self.lstm = nn.LSTM(in_dim, hidden, batch_first=True, bidirectional=True)

    def forward(self, x):                                   # x [B,10,98]
        if x.ndim != 3 or x.shape[1] != 10 or x.shape[2] != self.in_dim:
            raise ValueError(f"expected [B,10,{self.in_dim}], got {tuple(x.shape)}")
        _, (h, _) = self.lstm(x)                            # h [2,B,64]
        return torch.cat([h[0], h[1]], dim=1)               # [B,128]


class SequenceNet(nn.Module):
    def __init__(self, num_classes=4, dropout=0.2, in_dim=98):
        super().__init__()
        self.encoder = SequenceEncoder(in_dim=in_dim)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(128, num_classes)             # temporary head, discarded after training

    def forward(self, x):
        return self.head(self.drop(self.encoder(x)))
