"""GAT graph encoder written to match the authors' MATLAB code (1Experiments.m: gatEmbedStandalone).

Per graph, with H = number of hidden units (64) and F = 8 node features:
    H_i   = ELU(W x_i)                         W: [64, 8], Glorot-uniform, no bias
    e_ij  = LeakyReLU_0.2( aDst . H_i + aSrc . H_j )      i = receiver, j = sender
    alpha = softmax over senders j of e_ij, restricted to the edges of A (self-loops included)
    H2_i  = sum_j alpha_ij H_j
    beta  = softmax over nodes of (pool . H2_i)
    z     = sum_i beta_i H2_i                  -> 64-D graph embedding
Temporary head (training only, discarded afterwards): logits = wc z + bc, 4 classes.

The MATLAB softmaxes add 1e-8 to the denominator and mask with A; this file does the same.
This implementation is batched over padded graphs but gives the same numbers graph by graph
(tests/test_gat_authors.py compares it with a plain per-graph reference).
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

NEG = -1e4          # MATLAB adds single(-1e4) to non-edges
EPS = 1e-8


class AuthorsGAT(nn.Module):
    def __init__(self, in_features=8, hidden=64, num_classes=4, leaky_slope=0.2):
        super().__init__()
        self.hidden, self.slope = hidden, leaky_slope
        limit = math.sqrt(6.0 / (in_features + hidden))                 # glorotStandalone(H, F)
        self.W = nn.Parameter((torch.rand(hidden, in_features) * 2 - 1) * limit)
        self.a_src = nn.Parameter(0.01 * torch.randn(hidden))
        self.a_dst = nn.Parameter(0.01 * torch.randn(hidden))
        self.pool = nn.Parameter(0.01 * torch.randn(hidden))
        self.wc = nn.Parameter(0.01 * torch.randn(num_classes, hidden))   # temporary head
        self.bc = nn.Parameter(torch.zeros(num_classes))

    def embed(self, X, A, node_mask):
        """X [B,N,F]; A [B,N,N] with A[b,receiver,sender]=1 (self-loops included); node_mask [B,N] bool.
        Returns graph embeddings [B,64]."""
        H = Fn.elu(X @ self.W.T)                                         # [B,N,64]
        s = H @ self.a_src                                               # sender term   [B,N]
        d = H @ self.a_dst                                               # receiver term [B,N]
        E = d.unsqueeze(2) + s.unsqueeze(1)                              # [B,receiver,sender]
        E = torch.maximum(self.slope * E, E)                             # LeakyReLU 0.2
        mask = A.to(E.dtype)
        E = E + (1 - mask) * NEG
        Emax = E.max(dim=2, keepdim=True).values
        w = torch.exp(E - Emax) * mask
        alpha = w / (w.sum(dim=2, keepdim=True) + EPS)
        H2 = alpha @ H                                                   # [B,N,64]
        q = H2 @ self.pool                                               # [B,N]
        nm = node_mask.to(q.dtype)
        q = q.masked_fill(~node_mask, float("-inf"))
        q = q - q.max(dim=1, keepdim=True).values
        b = torch.exp(q) * nm
        beta = b / (b.sum(dim=1, keepdim=True) + EPS)
        return (beta.unsqueeze(2) * H2).sum(dim=1)                       # [B,64]

    def logits(self, z):
        return z @ self.wc.T + self.bc

    def loss(self, z, y):
        """Cross-entropy written as in MATLAB: -sum(target * log(softmax + 1e-8)). Mean over the batch."""
        l = self.logits(z)
        l = l - l.max(dim=1, keepdim=True).values
        p = torch.exp(l) / torch.exp(l).sum(dim=1, keepdim=True)
        return -(torch.log(p[torch.arange(len(y)), y] + EPS)).mean()


class GraphStore:
    """Reads graphs_<convention>.npz (export_graphs.py) and builds padded dense batches."""

    def __init__(self, path):
        d = np.load(path, allow_pickle=True)
        self.graph_id = d["graph_id"].astype(str)
        self.split = d["split"].astype(str)
        self.label = d["label_id"].astype(np.int64)
        self.valid = d["valid"].astype(bool)
        self.no, self.eo = d["node_offsets"], d["edge_offsets"]
        self.X, self.E = d["X"].astype(np.float32), d["edge_index"]
        self.n_nodes = d["n_nodes"]
        self.stats_raw = d["stats_raw"]

    def __len__(self):
        return len(self.graph_id)

    def batch(self, idx, device="cpu"):
        idx = np.asarray(idx)
        n = self.n_nodes[idx]
        nmax = int(n.max())
        B = len(idx)
        X = np.zeros((B, nmax, self.X.shape[1]), np.float32)
        A = np.zeros((B, nmax, nmax), np.float32)
        m = np.zeros((B, nmax), bool)
        for b, g in enumerate(idx):
            k = int(n[b])
            X[b, :k] = self.X[self.no[g]:self.no[g + 1]]
            e = self.E[:, self.eo[g]:self.eo[g + 1]]
            A[b, e[1], e[0]] = 1.0                                       # A[receiver, sender]
            m[b, :k] = True
        t = lambda a: torch.from_numpy(a).to(device)
        return t(X), t(A), t(m), t(self.label[idx])
