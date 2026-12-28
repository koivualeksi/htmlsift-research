# Blite (Post-GRU Tree Pooling) Ablation Note

During `0.5.0` development we evaluated adding a 1-round bottlenecked leave-one-out
(LOO) DOM tree-pooling stage (`Blite`) on top of `StructNet + BiGRU` (`TS`). We
shipped `StructNet + BiGRU` without tree pooling in `0.5.0` (subsequently exported as a
pure-NumPy fp16 head + `r64 int4-asym` table + 64k pruned BPE tokenizer, dropping
`onnxruntime` altogether). This note records how `Blite` worked and its exact ablation
numbers in case we revisit it.

## How `Blite` works

### 1. Four DOM group IDs per row (`groups [n, 4]`, `-1` if absent)
Computed inside the same single-pass DOM walk (`collect_struct`):
- `groups[:, 0]` (**record**): nearest ancestor whose parent has `>= 2` children
  sharing the same `(tag, normalized_class)` signature (e.g. a card or list item).
- `groups[:, 1]` (**list**): the parent container of that repeated-sibling record.
- `groups[:, 2]` (**region**): the outermost HTML5/ARIA landmark ancestor-or-self
  element (`header`, `nav`, `main`, `aside`, `footer`, `article`, `form`), or the
  top-level `body` child holding the row when outside any landmark.
- `groups[:, 3]` (**twin**): rows sharing the exact same full-path signature
  `hash((parent_full, (tag, norm_class)))` when `count >= 2`.

### 2. Bottlenecked LOO residual block (after BiGRU)
Given BiGRU hidden states `h [n, 512]`:
1. Project through a 64-d bottleneck: `p = mp_down(mp_norm(h))` (`512 -> 64`).
2. For each `k in 0..3`, compute the leave-one-out mean `m[k]` of `p` over all
   *other* rows sharing `groups[i, k] >= 0` (singletons and `-1` get zeros).
3. Zero-initialized residual MLP (`mp_w2` weights/bias initialized to 0 so step 0
   matches `StructNet + BiGRU`):
   `h = h + mp_w2(GELU(mp_w1(cat([p, m[0], m[1], m[2], m[3]]))))` (`320 -> 128 -> 512`).
4. Final linear `out(h)` (`512 -> 1`).

Adds `+141k` parameters (`1.75M -> 1.89M`), `0.59 MB` ONNX (`mini-post.onnx`), and
`~1.0 ms` mean CPU latency per page.

### 3. ONNX opset-17 export pattern (4-graph split)
Because tree pooling needs the full-page BiGRU hidden states `h [n, 512]`, `Blite`
splits the head into 4 graphs instead of 3:
1. `mini-struct.onnx`: `(tags, cls, abc, num) -> svec [n, 64]`
2. `mini-gru-fwd.onnx` / `mini-gru-bwd.onnx`: stateful chunked GRU directions
   returning `(y [1, c, 256], h_out [1, 1, 256])` (without the output projection).
3. `mini-post.onnx`: `(h [n, 512], grp [n, 4]) -> logits [n]`.

To make `group_mean` ONNX-exportable without dynamic empty-tensor edge cases, shift
group IDs by `+1` (`g1 = gk + 1`) so `-1` lands in a dummy sink bucket `0`, ensuring
`nb = g1.amax() + 1 >= 1` for `scatter_add`:

```python
g1 = gk + 1
nb = g1.amax() + 1
idx = g1.unsqueeze(1).expand(-1, p.shape[1])
sums = torch.zeros((nb, p.shape[1]), dtype=p.dtype, device=p.device).scatter_add(0, idx, p)
cnts = torch.zeros((nb, 1), dtype=p.dtype, device=p.device).scatter_add(
    0, g1.unsqueeze(1), torch.ones((p.shape[0], 1), dtype=p.dtype, device=p.device)
)
denom = cnts[g1] - 1.0
valid = (gk >= 0).unsqueeze(1) & (denom > 0.5)
out = torch.where(valid, (sums[g1] - p) / denom.clamp(min=1.0), torch.zeros_like(p))
```

This passed the ONNX parity gate with `0/4,555` flips at `CHUNK=2048` and `16`
(`max |dp| = 2.86e-6`).

## Ablation results (`r128 int8`, apples-to-apples, zero-shot on public boards)

| Board | `0.4.0` arch (`r2` data) | `TS` (`StructNet + BiGRU`) | `Blite` (`+ tree pool`) | `TS -> Blite` delta (95% CI) |
|---|---:|---:|---:|---|
| Neutral (`547`, in-domain) | 0.8487 | 0.8694 | 0.8796 | `+1.02 [-0.01, +2.05]` |
| WCXB Dev (`1,497`) | 0.8544 | 0.8627 | 0.8630 | `+0.03 [-0.37, +0.43]` |
| WCXB Test (`511`) | 0.8628 | 0.8936 | 0.8895 | `-0.41 [-1.13, +0.25]` |
| DAnIEL macro (`1,689`) | 0.8609 | 0.8934 | 0.9067 | `+1.32* [+0.68, +1.97]` |
| WMB all (`7,824`) | 0.8412 | 0.8516 | 0.8537 | `+0.21 [-0.07, +0.49]` |

`Blite` at `r64 int4-asym` (18.15 MB) scored `0.8793` Neutral, `0.8527` WMB all,
`0.6451` WMB 545, `0.8645 / 0.8923` WCXB Dev/Test, and `0.9064` DAnIEL macro.

## Decision

`TS` (`StructNet + BiGRU`) captured the statistically significant gain across every
public board while keeping the runtime minimal (and directly exportable to the shipped
pure-NumPy fp16 runtime). Tree pooling only reached statistical significance
on DAnIEL (`+1.32*`) and borderline on Neutral (`+1.02`), so we deferred it until a
later release if repeated-template / multilingual news accuracy becomes a priority.
