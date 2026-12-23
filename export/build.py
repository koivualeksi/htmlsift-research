"""Build the mini artifact from a trained keeper (torch-side, one-time).

build_table_int8 hand-builds the int8-stored token-embedding graph of a full-width keeper
(ORT's quantizers skip the Gather an embedding is); build_table_lowrank writes the r-wide
table of a low-rank keeper (proj) as two .npy arrays the runtime memory-maps, or, for the
bundles before 0.4.0, as the same kind of graph; build_head_split exports the trained
BiGRU head as its two stateful directions (build_head_onnx, the single graph of older
bundles, stays for their gate). Each returns the
torch reference object (int8-dequantized embedder / the head) so export/gate.py can check the
built graph reproduces torch bit-for-bit before anything ships. Not a runtime import -- the
production repo runs export/infer.py, never this.
"""
import copy
from pathlib import Path

import numpy as np
import onnx
import torch
from htmlsift.core.features import feature_dim
from onnx import TensorProto, helper, numpy_helper

from core.model import (
    TableEmbedder,
    build_head,
    build_table_embedder,
    lowrank_embedder,
)
from core.quant import lowrank_table
from core.struct_head import (
    N_ABC,
    STRUCT_CLS_WORDS,
    STRUCT_NUM_DIM,
    STRUCT_PATH,
    StructHead,
    lowrank_table_int4_asym,
    unpack_int4_asym,
)
from export.paths import mini_paths, struct_numpy_paths, struct_paths

IR_VERSION = 10                                     # onnxruntime CUDA-12 build (1.22) supports max IR 10


def _table_graph(q, scale, out, ln_w=None, eps=None):
    """Write the int8 table graph: int8 rows q [V, W] + per-row fp32 scale [V, 1] as
    initializers, gather -> cast fp32 -> *scale, then LayerNorm in-graph only when ln_w
    is given (a low-rank table has it folded into its rows)."""
    inits = [numpy_helper.from_array(q, "table_int8"),
             numpy_helper.from_array(scale.astype(np.float32), "scale")]
    nodes = [helper.make_node("Gather", ["table_int8", "ids"], ["g_i8"], axis=0),
             helper.make_node("Cast", ["g_i8"], ["g_f"], to=TensorProto.FLOAT),
             helper.make_node("Gather", ["scale", "ids"], ["sc"], axis=0),
             helper.make_node("Mul", ["g_f", "sc"], ["deq" if ln_w is not None else "out"])]
    if ln_w is not None:
        inits.append(numpy_helper.from_array(ln_w.astype(np.float32), "ln_w"))
        nodes.append(helper.make_node("LayerNormalization", ["deq", "ln_w"], ["out"],
                                      axis=-1, epsilon=float(eps)))
    graph = helper.make_graph(
        nodes, "mini_table_int8",
        [helper.make_tensor_value_info("ids", TensorProto.INT64, ["t"])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, ["t", q.shape[1]])], inits)
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = IR_VERSION
    onnx.checker.check_model(m)
    onnx.save(m, str(out))


def build_table_int8(emb, out):
    """The int8-stored token-embedding graph from a fp32 table embedder
    (build_table_embedder): per-row symmetric int8 weights + per-row fp32 scale as
    initializers, then gather -> cast fp32 -> *scale -> LayerNorm in-graph. Arm-independent
    (the table is frozen granite). Hand-built because ORT's quantizers skip the Gather an
    embedding is. Scale/round match core.quant.emb_int8_fakequant. Dequantizes `emb` IN PLACE
    so the caller holds the exact torch int8 reference the graph encodes (the gate compares
    against it)."""
    w = emb.tok.weight.data
    scale = (w.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(1e-12)
    table = torch.round(w / scale).clamp(-127, 127).to(torch.int8).numpy()
    assert emb.norm.bias is None                    # granite embeddings.norm: no bias, eps 1e-12
    _table_graph(table, scale.numpy(), out, emb.norm.weight.detach().numpy(), emb.norm.eps)
    emb.tok.weight.data.copy_(torch.from_numpy(table.astype(np.float32)) * scale)   # int8 ref
    return emb


def _table_npy(q, scale, out):
    """Write the int8 rows and the fp32 per-row scale as the (q, scale) .npy pair `out`.
    Only a table without LayerNorm can ship this way: the runtime's numpy gather -> cast ->
    *scale is the graph's exact op sequence, an in-graph LayerNorm would have no exact
    numpy twin."""
    q_out, scale_out = out
    np.save(q_out, np.ascontiguousarray(q))
    np.save(scale_out, np.ascontiguousarray(scale, dtype=np.float32))


def build_table_lowrank(emb, proj, out):
    """The r-wide int8 table of a low-rank keeper from the fp32 table embedder: the
    core.quant.lowrank_table rows, LayerNorm folded in. `out` is the (q, scale) .npy pair
    (0.4.0+) or one .onnx path (the graph of earlier bundles). Returns
    core.model.lowrank_embedder(emb, proj) -- the very reference core.loader runs -- so
    the gate checks the artifact against what was scored, not a build-side copy."""
    q, scale = lowrank_table(emb.tok.weight, emb.norm, proj)
    if isinstance(out, tuple):
        _table_npy(q.numpy(), scale.numpy(), out)
    else:
        _table_graph(q.numpy(), scale.numpy(), out)
    return lowrank_embedder(emb, proj)


class _DirectionHead(torch.nn.Module):
    """One direction of a BiGRUHead with its half of the output Linear: (x [1, c, d_in],
    h_in [1, 1, H]) -> (logits [1, c], h_out). The reverse direction is the forward GRU over
    the flipped chunk, flipped back; its h_out is the state at the chunk's first block, the
    h_in of the chunk to its left."""

    def __init__(self, gru, out, reverse):
        super().__init__()
        self.gru, self.out, self.reverse = gru, out, reverse

    def forward(self, x, h_in):
        if self.reverse:
            x = x.flip(1)
        y, h = self.gru(x, h_in)
        if self.reverse:
            y = y.flip(1)
        return self.out(y).squeeze(-1), h


def split_head(head):
    """BiGRUHead -> (fwd, bwd) _DirectionHeads whose logits sum to the head's:
    out([h_f; h_b]) = W_f h_f + W_b h_b + b. The directions never read each other's state,
    so each one chunks exactly by carrying its state; the bias rides bwd only."""
    hid, sd = head.gru.hidden_size, head.gru.state_dict()
    parts = []
    for sfx, cols, reverse in (("", slice(0, hid), False), ("_reverse", slice(hid, 2 * hid), True)):
        gru = torch.nn.GRU(head.gru.input_size, hid, batch_first=True)
        gru.load_state_dict({k: sd[k + sfx] for k in
                             ("weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0")})
        out = torch.nn.Linear(hid, 1, bias=reverse)
        with torch.no_grad():
            out.weight.copy_(head.out.weight[:, cols])
            if reverse:
                out.bias.copy_(head.out.bias)
        parts.append(_DirectionHead(gru, out, reverse).eval())
    return tuple(parts)


def _load_head(ck, d_in):
    """The keeper's trained BiGRU head, eval() so dropout is identity; the head's mask arg
    defaults None (per-page inference)."""
    head = build_head("bigru", d_in=d_in, hidden=ck.get("hidden", 256))
    head.load_state_dict(ck["head_state"])
    return head.eval()


def _save_ir(out):
    m = onnx.load(str(out))
    m.ir_version = IR_VERSION
    onnx.save(m, str(out))


def build_head_onnx(ck, d_in, out):
    """The trained BiGRU head as one ONNX graph (pooled+features [1, n, d_in] -> logits
    [1, n]), the head of bundles before the split. Returns the torch head (the self-gate's
    reference)."""
    head = _load_head(ck, d_in)

    class Wrap(torch.nn.Module):
        def __init__(self, h):
            super().__init__()
            self.h = h

        def forward(self, x):
            return self.h(x)

    # export a copy: torch.onnx.export mutates an nn.GRU in place (flatten_parameters
    # during tracing), so exporting head itself would corrupt the reference the gate reuses.
    torch.onnx.export(Wrap(copy.deepcopy(head)), (torch.zeros(1, 64, d_in),), str(out),
                      input_names=["x"], output_names=["logits"],
                      dynamic_axes={"x": {1: "n"}, "logits": {1: "n"}},
                      opset_version=17, dynamo=False)
    _save_ir(out)
    return head


def build_head_split(ck, d_in, fwd_out, bwd_out):
    """The trained BiGRU head as two stateful one-direction graphs, (x [1, c, d_in], h_in
    [1, 1, H]) -> (logits [1, c], h_out), whose logits sum to the head's: the runtime sweeps
    chunks of the page through each (export/infer.py), so peak memory follows the chunk,
    not the page. Returns the torch BiGRUHead (the self-gate's reference)."""
    head = _load_head(ck, d_in)
    hid = head.gru.hidden_size
    for part, out in zip(split_head(copy.deepcopy(head)), (fwd_out, bwd_out)):
        torch.onnx.export(part, (torch.zeros(1, 64, d_in), torch.zeros(1, 1, hid)), str(out),
                          input_names=["x", "h_in"], output_names=["logits", "h_out"],
                          dynamic_axes={"x": {1: "c"}, "logits": {1: "c"}},
                          opset_version=17, dynamo=False)
        _save_ir(out)
    return head


def build_mini(ck, out_dir):
    """Build the mini under out_dir from keeper ck; return (table_p, (fwd_p, bwd_p), emb,
    head, d_in): the table -- the (q, scale) .npy pair of a low-rank keeper, the int8 graph
    of a full-width one -- and the split head pair. d_in = table width + feature width --
    the width the head was trained with (r for a low-rank keeper), derived here so
    release.py and the parity test never re-derive it."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table_onnx, table_npy, _, fwd_p, bwd_p = mini_paths(out_dir)
    emb = build_table_embedder(ck["model"], int8=False)
    if ck.get("proj") is not None:
        table_p = table_npy
        emb = build_table_lowrank(emb, ck["proj"], table_p)
    else:
        table_p = table_onnx
        build_table_int8(emb, table_p)
    d_in = emb.hidden_size + feature_dim(ck.get("feats"))
    head = build_head_split(ck, d_in, fwd_p, bwd_p)
    return table_p, (fwd_p, bwd_p), emb, head, d_in


# ---- 0.5.0+: int4-asym table + StructNet + split BiGRU head ----

def _table_npy_q4(q4, scale, vmin, out):
    q4_out, scale_out, min_out = out
    np.save(q4_out, np.ascontiguousarray(q4, dtype=np.uint8))
    np.save(scale_out, np.ascontiguousarray(scale, dtype=np.float16))
    np.save(min_out, np.ascontiguousarray(vmin, dtype=np.float16))


def build_struct(ck, out_dir):
    """Build a 0.5.0+ StructNet + split BiGRU bundle under out_dir from keeper ck; return
    (table_p, struct_p, (fwd_p, bwd_p), emb, head).

    Writes mini-table-{q4,scale,min}.npy and the 3 ONNX graphs (mini-struct.onnx,
    mini-head-fABC-fwd.onnx, mini-head-fABC-bwd.onnx) at opset 17 / IR 10, and returns
    the torch reference (TableEmbedder, StructHead) for export/gate.py."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table_p, struct_p, (fwd_p, bwd_p) = struct_paths(out_dir)

    if "table_q" in ck and "table_min" in ck:
        q4 = np.asarray(ck["table_q"], dtype=np.uint8)
        scale = np.asarray(ck["table_scale"], dtype=np.float16)
        vmin = np.asarray(ck["table_min"], dtype=np.float16)
    elif ck.get("proj") is not None and ck.get("model") is not None:
        fp32_emb = build_table_embedder(ck["model"], int8=False)
        q4_t, scale_t, vmin_t = lowrank_table_int4_asym(
            fp32_emb.tok.weight, fp32_emb.norm, ck["proj"])
        q4, scale, vmin = q4_t.numpy(), scale_t.numpy(), vmin_t.numpy()
    else:
        raise ValueError("struct keeper must carry (table_q, table_scale, table_min) or (model, proj)")
    _table_npy_q4(q4, scale, vmin, table_p)

    rank = int(q4.shape[1] * 2)
    deq = unpack_int4_asym(q4, scale, vmin)
    emb = TableEmbedder(torch.nn.Embedding.from_pretrained(deq, freeze=True),
                        torch.nn.Identity(), rank).eval()

    st = ck["state"]
    hidden = st["gru.weight_hh_l0"].shape[1]
    d_struct = st["struct.mlp.3.weight"].shape[0]
    head = StructHead(d_text=rank, hidden=hidden, d_struct=d_struct)
    head.load_state_dict(st)
    head.eval()

    # 1. mini-struct.onnx
    struct_mod = copy.deepcopy(head.struct).eval()
    n_tr = 16
    torch.onnx.export(
        struct_mod,
        (torch.zeros(n_tr, STRUCT_PATH, dtype=torch.long),
         torch.zeros(n_tr, STRUCT_PATH, STRUCT_CLS_WORDS, dtype=torch.long),
         torch.zeros(n_tr, N_ABC, dtype=torch.float32),
         torch.zeros(n_tr, STRUCT_NUM_DIM, dtype=torch.float32)),
        str(struct_p),
        input_names=["tags", "cls", "abc", "num"],
        output_names=["svec"],
        dynamic_axes={"tags": {0: "n"}, "cls": {0: "n"}, "abc": {0: "n"},
                      "num": {0: "n"}, "svec": {0: "n"}},
        opset_version=17,
        dynamo=False,
    )
    _save_ir(struct_p)

    # 2 & 3. mini-head-fABC-fwd.onnx, mini-head-fABC-bwd.onnx (reuses 0.4.0 split_head)
    d_in = rank + d_struct
    for part, out in zip(split_head(copy.deepcopy(head)), (fwd_p, bwd_p)):
        torch.onnx.export(
            part,
            (torch.zeros(1, 64, d_in), torch.zeros(1, 1, hidden)),
            str(out),
            input_names=["x", "h_in"],
            output_names=["logits", "h_out"],
            dynamic_axes={"x": {1: "c"}, "logits": {1: "c"}},
            opset_version=17,
            dynamo=False,
        )
        _save_ir(out)

    return table_p, struct_p, (fwd_p, bwd_p), emb, head


def build_struct_numpy(ck, out_dir, old_ids=None):
    """Build a 0.5.0+ pure-NumPy StructNet + BiGRU bundle under out_dir from keeper ck;
    return (table_p, head_npz_p, emb, head).

    Writes mini-table-{q4,scale,min}.npy (optionally sliced by `old_ids` for a pruned
    tokenizer) and mini-head-fp16.npz (compressed fp16 StructHead weights), and returns
    the torch reference (TableEmbedder, StructHead) for export/gate.py."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table_p, head_npz_p = struct_numpy_paths(out_dir)

    if "table_q" in ck and "table_min" in ck:
        q4 = np.asarray(ck["table_q"], dtype=np.uint8)
        scale = np.asarray(ck["table_scale"], dtype=np.float16)
        vmin = np.asarray(ck["table_min"], dtype=np.float16)
    elif ck.get("proj") is not None and ck.get("model") is not None:
        fp32_emb = build_table_embedder(ck["model"], int8=False)
        q4_t, scale_t, vmin_t = lowrank_table_int4_asym(
            fp32_emb.tok.weight, fp32_emb.norm, ck["proj"])
        q4, scale, vmin = q4_t.numpy(), scale_t.numpy(), vmin_t.numpy()
    else:
        raise ValueError("struct keeper must carry (table_q, table_scale, table_min) or (model, proj)")

    if old_ids is not None:
        idx = np.asarray(old_ids, dtype=np.int64)
        q4, scale, vmin = q4[idx], scale[idx], vmin[idx]
    _table_npy_q4(q4, scale, vmin, table_p)

    rank = int(q4.shape[1] * 2)
    deq = unpack_int4_asym(q4, scale, vmin)
    emb = TableEmbedder(torch.nn.Embedding.from_pretrained(deq, freeze=True),
                        torch.nn.Identity(), rank).eval()

    st = ck["state"]
    hidden = st["gru.weight_hh_l0"].shape[1]
    d_struct = st["struct.mlp.3.weight"].shape[0]
    head = StructHead(d_text=rank, hidden=hidden, d_struct=d_struct)
    head.load_state_dict(st)
    head.eval()

    st_fp16 = {k: v.detach().cpu().numpy().astype(np.float16) for k, v in head.state_dict().items()}
    np.savez_compressed(head_npz_p, **st_fp16)
    # Match the fp16-rounded weights the artifact encodes so the parity gate checks
    # exact forward equivalence between torch and numpy_infer (same contract as build_table_int8).
    head.load_state_dict({k: torch.from_numpy(v.astype(np.float32)) for k, v in st_fp16.items()})
    head.eval()

    return table_p, head_npz_p, emb, head
