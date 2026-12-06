"""Unit: the page-context heads (bigru_film, bigru_kslot) start as the BiGRU they wrap,
and their masked batch forward matches the per-page forward on real rows."""
import pytest
import torch

from core.model import build_head


@pytest.mark.parametrize("kind", ["bigru_film", "bigru_kslot"])
def test_zero_init_is_the_bigru(kind):
    torch.manual_seed(0)
    head = build_head(kind, 8, hidden=16).eval()
    plain = build_head("bigru", 8, hidden=16).eval()
    plain.load_state_dict({k: v for k, v in head.state_dict().items() if k in plain.state_dict()})
    x = torch.randn(1, 7, 8)
    torch.testing.assert_close(head(x), plain(x))


@pytest.mark.parametrize("kind", ["bigru_film", "bigru_kslot"])
def test_masked_batch_matches_per_page(kind):
    torch.manual_seed(0)
    head = build_head(kind, 8, hidden=16).eval()
    for p in head.parameters():                   # leave zero init so the mix is live
        torch.nn.init.normal_(p, std=0.3)
    pages = [torch.randn(5, 8), torch.randn(3, 8)]
    x = torch.zeros(2, 5, 8)
    mask = torch.ones(2, 5, dtype=torch.bool)
    for r, p in enumerate(pages):
        x[r, :len(p)] = p
        mask[r, :len(p)] = False
    batch = head(x, mask)
    for r, p in enumerate(pages):
        torch.testing.assert_close(batch[r, :len(p)], head(p[None])[0], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("kind", ["bigru_film", "bigru_kslot"])
def test_mix_sees_the_whole_page(kind):
    """Changing the last row moves the first row's logit through the page term, beyond
    what the backward GRU alone carries."""
    torch.manual_seed(0)
    head = build_head(kind, 8, hidden=16).eval()
    for p in head.parameters():
        torch.nn.init.normal_(p, std=0.3)
    x = torch.randn(1, 6, 8)
    y = x.clone()
    y[0, -1] += 5.0
    h_x, h_y = head.gru(x)[0], head.gru(y)[0]
    gru_only = head.out(h_y)[0, 0] - head.out(h_x)[0, 0]
    full = head(y)[0, 0] - head(x)[0, 0]
    assert not torch.isclose(full, gru_only)
