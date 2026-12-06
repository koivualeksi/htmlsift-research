"""Unit: the split head is the BiGRU head. split_head's fwd/bwd pair, swept over a page in
chunks (fwd left to right, bwd right to left, each carrying its state across chunk edges),
sums to BiGRUHead's logits within fp32 -- the decomposition the split ONNX export relies on,
checked before any graph is built.
"""
import pytest
import torch

from core.model import build_head
from export.build import split_head

D_IN, HIDDEN = 12, 256


def _swept(fwd, bwd, x, chunk):
    n = x.shape[1]
    starts = range(0, n, chunk)
    logits = torch.zeros(n)
    h = torch.zeros(1, 1, HIDDEN)
    for s in starts:
        lf, h = fwd(x[:, s:s + chunk], h)
        logits[s:s + chunk] = lf[0]
    h = torch.zeros(1, 1, HIDDEN)
    for s in reversed(starts):
        lb, h = bwd(x[:, s:s + chunk], h)
        logits[s:s + chunk] += lb[0]
    return logits


@pytest.fixture(scope="module")
def heads():
    torch.manual_seed(0)
    head = build_head("bigru", d_in=D_IN, hidden=HIDDEN).eval()
    with torch.no_grad():
        head.out.bias.fill_(0.3)                        # nonzero, so a doubled or dropped bias fails
    return head, *split_head(head)


@pytest.mark.parametrize("n", [1, 37, 300])
@pytest.mark.parametrize("chunk", [1, 7, 64, 4096])
def test_split_sweep_matches_bigru(heads, n, chunk):
    head, fwd, bwd = heads
    x = torch.randn(1, n, D_IN, generator=torch.Generator().manual_seed(n))
    with torch.no_grad():
        ref = head(x)[0]
        got = _swept(fwd, bwd, x, chunk)
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)
