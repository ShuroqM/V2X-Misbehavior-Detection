import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, torch
from gat_authors import AuthorsGAT


def reference(model, X, A):
    """One graph, plain loops, the MATLAB formulas written out (float64)."""
    W, aS, aD, pool = [p.detach().double().numpy() for p in (model.W, model.a_src, model.a_dst, model.pool)]
    Hh = X.astype(np.float64) @ W.T
    Hh = np.where(Hh > 0, Hh, np.exp(Hh) - 1)
    n = len(X); out = np.zeros_like(Hh)
    for i in range(n):
        nbr = [j for j in range(n) if A[i, j] > 0]
        e = np.array([aD @ Hh[i] + aS @ Hh[j] for j in nbr]); e = np.maximum(0.2 * e, e)
        a = np.exp(e - e.max()); a = a / (a.sum() + 1e-8)
        out[i] = sum(a[k] * Hh[j] for k, j in enumerate(nbr))
    q = out @ pool; b = np.exp(q - q.max()); b = b / (b.sum() + 1e-8)
    return (b[:, None] * out).sum(0)


def random_graph(rng, n):
    A = (rng.random((n, n)) < 0.4).astype(np.float32); np.fill_diagonal(A, 1)
    return rng.standard_normal((n, 8)).astype(np.float32), A


def pad(graphs, nmax):
    B = len(graphs); X = np.zeros((B, nmax, 8), np.float32); A = np.zeros((B, nmax, nmax), np.float32); m = np.zeros((B, nmax), bool)
    for b, (x, a) in enumerate(graphs):
        k = len(x); X[b, :k] = x; A[b, :k, :k] = a; m[b, :k] = True
    return torch.from_numpy(X), torch.from_numpy(A), torch.from_numpy(m)


def test_matches_reference_graph_by_graph():
    torch.manual_seed(0); rng = np.random.default_rng(0)
    model = AuthorsGAT(); gs = [random_graph(rng, n) for n in (2, 3, 5, 8, 12)]
    z = model.embed(*pad(gs, 12)).detach().numpy()
    for k, (x, a) in enumerate(gs):
        assert np.allclose(z[k], reference(model, x, a), atol=2e-5), k


def test_padding_does_not_change_result():
    torch.manual_seed(1); rng = np.random.default_rng(1)
    model = AuthorsGAT(); g = random_graph(rng, 4)
    z4 = model.embed(*pad([g], 4)); z12 = model.embed(*pad([g], 12))
    assert torch.allclose(z4, z12, atol=1e-6)


def test_shapes_finite_and_gradient():
    torch.manual_seed(2); rng = np.random.default_rng(2)
    model = AuthorsGAT(); gs = [random_graph(rng, n) for n in range(2, 13)]
    z = model.embed(*pad(gs, 12)); assert z.shape == (11, 64) and torch.isfinite(z).all()
    loss = model.loss(z, torch.tensor([0, 1, 2, 3] * 2 + [0, 1, 2])); loss.backward()
    for n, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), n


def test_node_order_invariance():
    torch.manual_seed(3); rng = np.random.default_rng(3)
    model = AuthorsGAT(); x, a = random_graph(rng, 6); perm = rng.permutation(6)
    z1 = model.embed(*pad([(x, a)], 6)); z2 = model.embed(*pad([(x[perm], a[np.ix_(perm, perm)])], 6))
    assert torch.allclose(z1, z2, atol=1e-5)
