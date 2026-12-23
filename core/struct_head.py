"""StructNet + BiGRU mini model primitives and int4-asym token table quantization.

Imports the structure feature layout and single-pass extractor from
`htmlsift.core.struct_features` so research and the published package stay in sync.
"""
import torch
from htmlsift.core.features import feature_dim
from htmlsift.core.struct_features import (
    STRUCT_CLS_BUCKETS,
    STRUCT_CLS_WORDS,
    STRUCT_N_TAGS,
    STRUCT_NUM_DIM,
    STRUCT_PATH,
    collect_struct,
    strip_md,
)
from torch import nn

__all__ = [
    "N_ABC",
    "STRUCT_CLS_BUCKETS",
    "STRUCT_CLS_WORDS",
    "STRUCT_NUM_DIM",
    "STRUCT_N_TAGS",
    "STRUCT_PATH",
    "StructHead",
    "StructNet",
    "collect_struct",
    "infer_struct_page",
    "lowrank_table_int4_asym",
    "pack_int4_asym",
    "strip_md",
    "unpack_int4_asym",
]

N_ABC = feature_dim("ABC")


class StructNet(nn.Module):
    """Per-row structure encoder from path tag/class ids, ABC features, and row
    fingerprint numbers -> [..., d_out]."""

    def __init__(self, d_out=64, d_emb=16, cls_drop=0.15):
        super().__init__()
        self.tag = nn.Embedding(STRUCT_N_TAGS, d_emb, padding_idx=0)
        self.cls = nn.Embedding(STRUCT_CLS_BUCKETS, d_emb, padding_idx=0)
        self.cls_drop = cls_drop
        d_in = STRUCT_PATH * 2 * d_emb + N_ABC + STRUCT_NUM_DIM
        self.mlp = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, 128),
            nn.GELU(),
            nn.Linear(128, d_out),
        )

    def forward(self, tags, cls, abc, num):
        if self.training and self.cls_drop:
            cls = cls * (torch.rand(cls.shape, device=cls.device) > self.cls_drop)
        ce = self.cls(cls)                                          # [..., P, W, E]
        cnt = (cls > 0).sum(-1, keepdim=True).clamp(min=1)          # [..., P, 1]
        steps = torch.cat([self.tag(tags), ce.sum(-2) / cnt], -1)   # [..., P, 2E]
        z = torch.cat([steps.flatten(-2), abc, num], -1)
        return self.mlp(z)


class StructHead(nn.Module):
    """StructNet + 1-layer BiGRU + linear projection to per-block logits."""

    def __init__(self, d_text=64, hidden=256, dropout=0.2, d_struct=64,
                 branch_drop=0.1, cls_drop=0.15):
        super().__init__()
        self.d_text = d_text
        self.d_struct = d_struct
        self.branch_drop = branch_drop
        self.struct = StructNet(d_out=d_struct, cls_drop=cls_drop)
        self.gru = nn.GRU(d_text + d_struct, hidden, num_layers=1,
                          bidirectional=True, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(2 * hidden, 1)

    def forward(self, tvec, tags, cls, abc, num, mask=None):
        unbatched = tvec.ndim == 2
        if unbatched:
            tvec = tvec[None]
            tags, cls = tags[None], cls[None]
            abc, num = abc[None], num[None]
        svec = self.struct(tags, cls, abc, num)
        if self.training and self.branch_drop:
            r = torch.rand(tvec.shape[0], 1, 1, device=tvec.device)
            tvec = tvec * (r >= self.branch_drop)
            svec = svec * ((r < self.branch_drop) | (r >= 2 * self.branch_drop))
        x = torch.cat([tvec, svec], dim=-1)
        if mask is None:
            h, _ = self.gru(x)
        else:
            lengths = (~mask).sum(1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(
                x, lengths, batch_first=True, enforce_sorted=False)
            h, _ = nn.utils.rnn.pad_packed_sequence(
                self.gru(packed)[0], batch_first=True, total_length=x.shape[1])
        logits = self.out(self.drop(h)).squeeze(-1)
        return logits[0] if unbatched else logits


def pack_int4_asym(t):
    """Per-row unsigned int4 asymmetric quantization, 2 values packed per uint8 byte
    (even columns in low nibble, odd in high nibble). Returns (q4 uint8 [..., r/2],
    scale fp16 [..., 1], vmin fp16 [..., 1])."""
    t = torch.as_tensor(t, dtype=torch.float32)
    if t.shape[-1] % 2 != 0:
        raise ValueError(f"int4 packing requires even width, got {t.shape[-1]}")
    vmin = t.amin(dim=-1, keepdim=True)
    vmax = t.amax(dim=-1, keepdim=True)
    scale = ((vmax - vmin) / 15.0).clamp_min(1e-12)
    q = torch.round((t - vmin) / scale).clamp(0, 15).to(torch.uint8)
    packed = q[..., 0::2] | (q[..., 1::2] << 4)
    return packed, scale.to(torch.float16), vmin.to(torch.float16)


def unpack_int4_asym(q4, scale, vmin):
    """Dequantize packed uint8 int4-asym (q4 [..., r/2], fp16 scale [..., 1], fp16
    vmin [..., 1]) -> float32 [..., r], matching export.infer._npy_table_q4 op for op."""
    q4 = torch.as_tensor(q4, dtype=torch.uint8)
    scale = torch.as_tensor(scale, dtype=torch.float16).float()
    vmin = torch.as_tensor(vmin, dtype=torch.float16).float()
    out = torch.empty((*q4.shape[:-1], q4.shape[-1] * 2), dtype=torch.float32,
                      device=q4.device)
    out[..., 0::2] = (q4 & 0x0F).float()
    out[..., 1::2] = (q4 >> 4).float()
    return out * scale + vmin


@torch.no_grad()
def lowrank_table_int4_asym(weight, norm, B, chunk=32768):
    """Per-row unsigned int4-asym of LN(e) . B^T from fp32 token table weight [V, H],
    with norm folded in. Returns (q4 uint8 [V, r/2], scale fp16 [V, 1], vmin fp16 [V, 1])."""
    Bt = B.T.to(weight.dtype)
    qs, ss, ms = [], [], []
    for i in range(0, weight.shape[0], chunk):
        t = norm(weight[i:i + chunk]) @ Bt
        q, s, m = pack_int4_asym(t)
        qs.append(q)
        ss.append(s)
        ms.append(m)
    return torch.cat(qs), torch.cat(ss), torch.cat(ms)


@torch.no_grad()
def infer_struct_page(emb, head, page, dev):
    """Torch reference forward for a StructNet + BiGRU page -> per-block probs (np.float32)."""
    from core.model import pool_table_page
    tvec = pool_table_page(emb, page, dev)
    st = page["struct"]
    tags = torch.from_numpy(st["tags"]).to(dev)
    cls = torch.from_numpy(st["cls"]).to(dev)
    abc = torch.from_numpy(st["abc"]).to(dev)
    num = torch.from_numpy(st["num"]).to(dev)
    logits = head(tvec, tags, cls, abc, num)
    return torch.sigmoid(logits).float().cpu().numpy()
