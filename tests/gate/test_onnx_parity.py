"""Gate: the built mini ONNX graphs reproduce the torch mini bit-for-bit (0 flips at the
0.5 threshold). Same value-independence as tests/gate/test_pool -- random ids / membership /
features are a complete check -- so a tiny offline table embedder + head stand in for granite;
export/gate.parity runs the shipped load_mini forward against the torch reference. The split
head is gated at the shipped chunk (its long random page spans chunks) and at chunk 16 (every
page does); the single head graph of bundles before the split keeps its own case. §4.
"""
import pytest
import torch
import torch.nn as nn

from core.model import TableEmbedder, build_head
from export.build import build_head_onnx, build_head_split, build_table_int8, build_table_lowrank
from export.gate import parity
from export.infer import CHUNK

H, V, K, HIDDEN = 32, 200, 3, 16


def _embedder():
    return TableEmbedder(nn.Embedding(V, H), nn.LayerNorm(H, bias=False, eps=1e-12), H)


def _ck(d_in):
    return {"head_state": build_head("bigru", d_in=d_in, hidden=HIDDEN).state_dict(),
            "hidden": HIDDEN}


def _split(tmp_path, d_in):
    pair = tmp_path / "fwd.onnx", tmp_path / "bwd.onnx"
    return pair, build_head_split(_ck(d_in), d_in, *pair)


@pytest.mark.parametrize("chunk", [CHUNK, 16])
def test_mini_onnx_parity_zero_flips(tmp_path, chunk):
    emb, d_in = _embedder(), H + K
    table_p = tmp_path / "table.onnx"
    build_table_int8(emb, table_p)                 # dequantizes emb in place -> int8 reference
    head_p, ref_head = _split(tmp_path, d_in)

    flips, n, _ = parity(table_p, head_p, emb, ref_head, d_in, chunk=chunk)
    assert n > 2 * CHUNK and flips == 0


@pytest.mark.parametrize("chunk", [CHUNK, 16])
def test_lowrank_mini_onnx_parity_zero_flips(tmp_path, chunk):
    r = 4
    d_in, table_p = r + K, tmp_path / "table.onnx"
    ref_emb = build_table_lowrank(_embedder(), torch.randn(r, H), table_p)
    assert ref_emb.hidden_size == r
    head_p, ref_head = _split(tmp_path, d_in)

    flips, n, _ = parity(table_p, head_p, ref_emb, ref_head, d_in, chunk=chunk)
    assert n > 2 * CHUNK and flips == 0


def test_single_head_onnx_parity_zero_flips(tmp_path):
    emb, d_in = _embedder(), H + K
    table_p, head_p = tmp_path / "table.onnx", tmp_path / "head.onnx"
    build_table_int8(emb, table_p)
    ref_head = build_head_onnx(_ck(d_in), d_in, head_p)

    flips, n, _ = parity(table_p, head_p, emb, ref_head, d_in)
    assert n > 2 * CHUNK and flips == 0
