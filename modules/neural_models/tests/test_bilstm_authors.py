import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pytest, torch
from bilstm_authors import SequenceEncoder, SequenceNet


@pytest.mark.parametrize("b", [1, 4, 32])
def test_shapes(b):
    z = SequenceEncoder()(torch.randn(b, 10, 98)); assert z.shape == (b, 128) and torch.isfinite(z).all()


def test_wrong_shapes_rejected():
    for shape in [(2, 9, 98), (2, 10, 97), (10, 98)]:
        with pytest.raises(ValueError):
            SequenceEncoder()(torch.randn(*shape))


def test_embedding_is_final_forward_and_backward_states():
    torch.manual_seed(0); enc = SequenceEncoder().eval(); x = torch.randn(3, 10, 98)
    out, (h, _) = enc.lstm(x)
    z = enc(x)
    assert torch.allclose(z[:, :64], out[:, -1, :64]) and torch.allclose(z[:, 64:], out[:, 0, 64:])


def test_embedding_has_no_dropout_but_head_does():
    torch.manual_seed(1); net = SequenceNet(dropout=0.5); x = torch.randn(8, 10, 98)
    net.train()
    assert torch.equal(net.encoder(x), net.encoder(x))                  # embedding path: deterministic even in train mode
    assert not torch.equal(net(x), net(x))                              # head path: dropout active in train mode
    net.eval(); assert torch.equal(net(x), net(x))


def test_gradients_reach_all_weights():
    net = SequenceNet(); net(torch.randn(4, 10, 98)).sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
