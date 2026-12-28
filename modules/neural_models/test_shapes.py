"""Neural Models shape tests. Run:  python test_shapes.py   (or: pytest -q test_shapes.py)"""
import itertools
import torch

from gat_prototype import GraphEncoder, GraphClassifierHead, pyg_available, make_pyg_encoder
from bilstm_prototype import SequenceEncoder, fuse_window

torch.manual_seed(0)


def synthetic_graph(n, kind, seed=0):
    """Random node features [n, 8] and a directed edge_index [2, E] (no self-loops)."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 8, generator=g)
    pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
    if kind == "sparse":                       # a chain 0->1->2->...
        pairs = [(i, i + 1) for i in range(n - 1)]
    elif kind == "medium":
        keep = torch.rand(len(pairs), generator=g) < 0.3
        pairs = [p for p, k in zip(pairs, keep) if k] or [(0, 1)]
    ei = torch.tensor(pairs, dtype=torch.long).t().contiguous()
    return x, ei


def test_graph_embedding_shapes_n2_to_n12():
    enc = GraphEncoder().eval()
    for n, kind in itertools.product(range(2, 13), ["sparse", "medium", "dense"]):
        x, ei = synthetic_graph(n, kind, seed=n)
        node_emb, graph_emb = enc(x, ei)
        assert node_emb.shape == (n, 64), (n, kind, node_emb.shape)
        assert graph_emb.shape == (64,), (n, kind, graph_emb.shape)
        assert torch.isfinite(node_emb).all() and torch.isfinite(graph_emb).all()


def test_duplicate_edges_and_self_loops_do_not_change_output():
    enc = GraphEncoder().eval()
    x, ei = synthetic_graph(6, "medium", seed=1)
    _, base = enc(x, ei)
    loops = torch.arange(6).repeat(2, 1)
    ei2 = torch.cat([ei, ei, loops], dim=1)   # duplicated edges + explicit self-loops
    _, again = enc(x, ei2)
    assert torch.allclose(base, again, atol=1e-6)


def test_node_order_does_not_change_graph_embedding():
    enc = GraphEncoder().eval()
    x, ei = synthetic_graph(7, "medium", seed=2)
    _, base = enc(x, ei)
    perm = torch.randperm(7, generator=torch.Generator().manual_seed(3))
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(7)
    _, permuted = enc(x[perm], inv[ei])        # node k of new graph = node perm[k] of old
    assert torch.allclose(base, permuted, atol=1e-5)


def test_edge_free_graph_still_works():
    enc = GraphEncoder().eval()
    x = torch.randn(3, 8)
    _, g = enc(x, torch.empty(2, 0, dtype=torch.long))
    assert g.shape == (64,) and torch.isfinite(g).all()


def test_bad_inputs_are_rejected():
    enc = GraphEncoder().eval()
    for bad_x in (torch.randn(4, 7), torch.randn(8)):
        try:
            enc(bad_x, torch.tensor([[0], [1]]))
            raise AssertionError("bad x accepted")
        except ValueError:
            pass
    try:
        enc(torch.randn(3, 8), torch.tensor([[0], [5]]))
        raise AssertionError("out-of-range edge accepted")
    except ValueError:
        pass


def test_window_fusion_is_98():
    enc = GraphEncoder().eval()
    _, g = enc(*synthetic_graph(5, "medium"))
    w = fuse_window(g, torch.randn(34))
    assert w.shape == (98,)


def test_bilstm_shape_128():
    seq = SequenceEncoder().eval()
    for b in (1, 4, 32):
        out = seq(torch.randn(b, 10, 98))
        assert out.shape == (b, 128) and torch.isfinite(out).all()
    try:
        seq(torch.randn(2, 9, 98))
        raise AssertionError("wrong sequence length accepted")
    except ValueError:
        pass


def test_end_to_end_ten_windows():
    enc, seq = GraphEncoder().eval(), SequenceEncoder().eval()
    windows = []
    for k in range(10):
        n = 2 + k                                # graphs of 2..11 nodes
        x, ei = synthetic_graph(n, "medium", seed=k)
        _, g = enc(x, ei)
        windows.append(fuse_window(g, torch.randn(34)))
    out = seq(torch.stack(windows).unsqueeze(0))   # [1, 10, 98] -> [1, 128]
    assert out.shape == (1, 128)


def test_gradients_flow_and_head_is_separate():
    enc, head = GraphEncoder(), GraphClassifierHead(num_classes=4)
    x, ei = synthetic_graph(5, "medium")
    _, g = enc(x, ei)
    loss = torch.nn.functional.cross_entropy(head(g).unsqueeze(0), torch.tensor([2]))
    loss.backward()
    assert all(p.grad is not None for p in enc.parameters())


def test_pyg_version_if_installed():
    if not pyg_available():
        print("  (PyTorch Geometric not installed: skipped)")
        return
    enc = make_pyg_encoder().eval()
    for n in range(2, 13):
        node_emb, g = enc(*synthetic_graph(n, "medium", seed=n))
        assert node_emb.shape == (n, 64) and g.shape == (64,)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"\nAll {len(tests)} tests passed.")
    print("graph embedding [64], window vector [98], sequence embedding [128] OK; N=2..12 OK")
