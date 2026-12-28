"""Neural Models - GAT prototype (plain PyTorch, no PyTorch Geometric needed).

Input : node features X [N, 8] and edge_index [2, E]
        edge_index[0] = sender (source), edge_index[1] = receiver (target)
Output: node embeddings [N, 64] and ONE graph embedding [64]

Source-backed (from my reading of Zhang et al. 2026, PLOS ONE; verify and cite
exact sections in training_notes.md):
  - node features projected to 64-D with a linear layer + ELU
  - attention over recorded neighbours, normalised with softmax
  - attention pooling gives a 64-D graph vector
  - self-loops, binary adjacency (repeated messages = one edge)
  - the GAT is first trained with a temporary graph-role4 head;
    that head is discarded afterwards (see GraphClassifierHead)

OPEN QUESTIONS (not confirmed, marked provisional in this code):
  - number of GAT layers and attention heads (here: 1 layer, 1 head)
  - LeakyReLU slope in the attention score (here: 0.2, the common default)
  - exact form of the attention pooling (here: softmax over a linear gate)

This is NOT claimed to be an exact reproduction of the paper's layer.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

NODE_FEATURES = 8      # the eight physical variables (names pending Classification)
EMBED_DIM = 64


class GATLayer(nn.Module):
    """Single-head graph attention layer on a dense mask (fine for N <= ~12)."""

    def __init__(self, in_dim: int, out_dim: int, negative_slope: float = 0.2):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim, bias=False)
        self.att_src = nn.Parameter(torch.empty(1, out_dim))
        self.att_dst = nn.Parameter(torch.empty(1, out_dim))
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)
        self.negative_slope = negative_slope

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor):
        n = h.size(0)
        wh = self.lin(h)                                   # [N, out]
        # mask[i, j] = True if node j sends to node i (binary; duplicates collapse)
        mask = torch.zeros(n, n, dtype=torch.bool, device=h.device)
        if edge_index.numel() > 0:
            mask[edge_index[1], edge_index[0]] = True
        mask.fill_diagonal_(True)                          # self-loops
        e_src = (wh * self.att_src).sum(-1)                # [N]
        e_dst = (wh * self.att_dst).sum(-1)                # [N]
        scores = F.leaky_relu(e_dst.unsqueeze(1) + e_src.unsqueeze(0),
                              self.negative_slope)         # [N(receiver), N(sender)]
        scores = scores.masked_fill(~mask, float("-inf"))
        alpha = torch.softmax(scores, dim=1)               # every row has a self-loop
        out = alpha @ wh                                   # [N, out]
        return F.elu(out), alpha


class AttentionPool(nn.Module):
    """Graph-level pooling: softmax-weighted sum of node embeddings -> [64]."""

    def __init__(self, dim: int):
        super().__init__()
        self.gate = nn.Linear(dim, 1)

    def forward(self, h: torch.Tensor):
        w = torch.softmax(self.gate(h), dim=0)             # [N, 1]
        return (w * h).sum(dim=0)                          # [dim]


class GraphEncoder(nn.Module):
    """Linear+ELU projection -> GAT layer -> attention pooling."""

    def __init__(self, in_dim: int = NODE_FEATURES, embed_dim: int = EMBED_DIM):
        super().__init__()
        self.proj = nn.Linear(in_dim, embed_dim)
        self.gat = GATLayer(embed_dim, embed_dim)
        self.pool = AttentionPool(embed_dim)
        self.in_dim = in_dim
        self.embed_dim = embed_dim

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor):
        """Returns (node_emb [N, 64], graph_emb [64]) - kept separate on purpose."""
        if x.ndim != 2 or x.size(1) != self.in_dim:
            raise ValueError(f"x must be [N, {self.in_dim}], got {tuple(x.shape)}")
        if edge_index.ndim != 2 or edge_index.size(0) != 2:
            raise ValueError(f"edge_index must be [2, E], got {tuple(edge_index.shape)}")
        if edge_index.numel() > 0 and int(edge_index.max()) >= x.size(0):
            raise ValueError("edge_index refers to a node that does not exist")
        h = F.elu(self.proj(x))
        node_emb, _ = self.gat(h, edge_index)
        graph_emb = self.pool(node_emb)
        return node_emb, graph_emb

    def encode_graphs(self, graphs):
        """graphs: list of (x, edge_index) -> [B, 64] graph embeddings."""
        return torch.stack([self(x, ei)[1] for x, ei in graphs])


class GraphClassifierHead(nn.Module):
    """TEMPORARY head used only while training the GAT, then discarded.
    The final classifier is the BiLSTM + Bagged Trees stage, not this head."""

    def __init__(self, embed_dim: int = EMBED_DIM, num_classes: int = 4):
        super().__init__()
        self.fc = nn.Linear(embed_dim, num_classes)

    def forward(self, graph_emb: torch.Tensor):
        return self.fc(graph_emb)                          # logits; softmax lives in the loss


def pyg_available() -> bool:
    try:
        import torch_geometric  # noqa: F401
        return True
    except Exception:
        return False


def make_pyg_encoder(in_dim: int = NODE_FEATURES, embed_dim: int = EMBED_DIM):
    """OPTIONAL PyTorch Geometric version. NOT tested by the author of this file
    (PyG could not be installed where this was written); run test_shapes.py to check."""
    from torch_geometric.nn import GATConv, AttentionalAggregation

    class PygGraphEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(in_dim, embed_dim)
            self.gat = GATConv(embed_dim, embed_dim, heads=1, add_self_loops=True)
            self.pool = AttentionalAggregation(gate_nn=nn.Linear(embed_dim, 1))

        def forward(self, x, edge_index):
            h = F.elu(self.proj(x))
            node_emb = F.elu(self.gat(h, edge_index))
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
            graph_emb = self.pool(node_emb, batch)[0]
            return node_emb, graph_emb

    return PygGraphEncoder()
