"""Gate: the built mini ONNX graphs reproduce the torch mini bit-for-bit (0 flips at the
0.5 threshold). Same value-independence as tests/gate/test_pool -- random ids / membership /
features are a complete check -- so a tiny offline table embedder + head stand in for granite;
export/gate.parity runs the shipped load_mini forward against the torch reference. The split
head is gated at the shipped chunk (its long random page spans chunks) and at chunk 16 (every
page does); the single head graph of bundles before the split keeps its own case. The
low-rank table is gated in both formats: the .npy pair (0.4.0+) and the table graph of
earlier bundles. §4.
"""
import numpy as np
import onnxruntime as ort
import pytest
import torch
from torch import nn

from core.model import TableEmbedder, build_head
from core.struct_head import StructHead, pack_int4_asym, unpack_int4_asym
from export.build import (
    build_head_onnx,
    build_head_split,
    build_struct,
    build_table_int8,
    build_table_lowrank,
)
from export.gate import parity, parity_struct
from export.infer import CHUNK, _npy_table, _npy_table_q4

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
@pytest.mark.parametrize("table", ["npy", "onnx"])
def test_lowrank_mini_onnx_parity_zero_flips(tmp_path, chunk, table):
    r = 4
    d_in = r + K
    table_p = ((tmp_path / "q.npy", tmp_path / "scale.npy") if table == "npy"
               else tmp_path / "table.onnx")
    ref_emb = build_table_lowrank(_embedder(), torch.randn(r, H), table_p)
    assert ref_emb.hidden_size == r
    head_p, ref_head = _split(tmp_path, d_in)

    flips, n, _ = parity(table_p, head_p, ref_emb, ref_head, d_in, chunk=chunk)
    assert n > 2 * CHUNK and flips == 0


def test_npy_table_bit_identical_to_table_graph(tmp_path):
    """The memory-mapped .npy table is the table graph's op sequence in numpy, so the two
    formats of one low-rank table must agree bit for bit, not within a tolerance."""
    torch.manual_seed(0)
    emb, proj = _embedder(), torch.randn(4, H)
    pair, graph = (tmp_path / "q.npy", tmp_path / "scale.npy"), tmp_path / "table.onnx"
    build_table_lowrank(emb, proj, pair)
    build_table_lowrank(emb, proj, graph)

    ids = np.random.default_rng(0).integers(0, V, 5000).astype(np.int64)
    sess = ort.InferenceSession(str(graph), providers=["CPUExecutionProvider"])
    assert np.array_equal(_npy_table(*pair)(ids), sess.run(["out"], {"ids": ids})[0])


def test_single_head_onnx_parity_zero_flips(tmp_path):
    emb, d_in = _embedder(), H + K
    table_p, head_p = tmp_path / "table.onnx", tmp_path / "head.onnx"
    build_table_int8(emb, table_p)
    ref_head = build_head_onnx(_ck(d_in), d_in, head_p)

    flips, n, _ = parity(table_p, head_p, emb, ref_head, d_in)
    assert n > 2 * CHUNK and flips == 0


@pytest.mark.parametrize("chunk", [CHUNK, 16])
def test_struct_onnx_parity_zero_flips(tmp_path, chunk):
    torch.manual_seed(0)
    r = 8
    q4, scale, vmin = pack_int4_asym(torch.randn(V, r))
    head = StructHead(d_text=r, hidden=HIDDEN, d_struct=16)
    ck = {
        "variant": "TS",
        "rank": r,
        "quant": "int4_asym",
        "state": head.state_dict(),
        "table_q": q4.numpy(),
        "table_scale": scale.numpy(),
        "table_min": vmin.numpy(),
    }
    table_p, struct_p, head_p, ref_emb, ref_head = build_struct(ck, tmp_path)
    flips, n, dp = parity_struct(table_p, struct_p, head_p, ref_emb, ref_head,
                                 trials=10, chunk=chunk)
    assert n > 2 * CHUNK and flips == 0 and dp < 1e-4

    # int4 unpack matches numpy mmap loader bit-for-bit
    ids = np.random.default_rng(0).integers(0, V, 500).astype(np.int64)
    assert np.array_equal(_npy_table_q4(*table_p)(ids),
                          unpack_int4_asym(q4, scale, vmin)[ids].numpy())
