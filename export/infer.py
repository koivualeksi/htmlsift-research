"""Torch-free onnxruntime forward for the mini artifact (int8 table + BiGRU head).

Mirrors core.model.infer_table_page -- embed, mean-pool by block membership, concat
features, head, sigmoid -- through the artifact export/build.py builds. The table is either
the (int8, scale) .npy pair (0.4.0+), memory-mapped so its pages are file-backed and shared
across processes rather than private heap, or the int8 table graph of earlier bundles. The
head is either the split pair (head_fwd + head_bwd, swept over the page in chunks, so peak
memory follows CHUNK rather than page length) or the single graph of earlier bundles. This
is the SHIPPED forward: the bench extractor, the parity gate, and the production runtime
all call load_mini, and `pool` is the single numpy mirror of core.model.pool they share.

Torch-free by contract: this module imports numpy + onnxruntime only, never torch, so
the production repo can lift it as the runtime unchanged.
"""
import numpy as np
import onnxruntime as ort

CHUNK = 2048                                        # blocks per head call; the package's, kept fixed


def pool(emb, members):
    """Token embeddings emb [T, H] -> per-block mean vectors [n, H]. A token-less block
    pools to zeros -- the numpy echo of core.model.pool (sum of nothing / 1)."""
    pooled = np.zeros((len(members), emb.shape[1]), dtype=np.float32)
    for i, mem in enumerate(members):
        if mem:
            pooled[i] = emb[mem].mean(0)
    return pooled


def _npy_table(q_path, scale_path):
    """The memory-mapped (int8 [V, r], fp32 scale [V, 1]) pair -> ids [T] -> emb [T, r]:
    the table graph's gather -> cast -> *scale, op for op, so the result is bit-identical."""
    q = np.load(q_path, mmap_mode="r")
    scale = np.load(scale_path, mmap_mode="r")

    def run(ids):
        emb = q.take(ids, 0).astype(np.float32)
        emb *= scale.take(ids, 0)                   # in place: one [T, r] fp32 buffer at peak
        return emb
    return run


def _split_head(fwd, bwd, chunk):
    """The two stateful head graphs -> x [n, d_in] -> logits [n]. logits = W_f h_f + W_b h_b
    + b: fwd sweeps chunks left to right writing its term, bwd sweeps right to left adding
    its own, each carrying its state across chunk edges -- exact, not windowed."""
    hid = fwd.get_inputs()[1].shape[2]

    def run(x):
        starts = range(0, len(x), chunk)
        logits = np.zeros(len(x), dtype=np.float32)
        for sess, order in ((fwd, starts), (bwd, reversed(starts))):
            h = np.zeros((1, 1, hid), dtype=np.float32)
            for s in order:
                part, h = sess.run(["logits", "h_out"], {"x": x[None, s:s + chunk], "h_in": h})
                logits[s:s + chunk] += part[0]
        return logits
    return run


def load_mini(table_path, head_path, threads=None, chunk=CHUNK):
    """The mini artifact -> infer_fn(page) -> per-block probs (np.float32): the same
    (page -> probs) contract as build_infer's table branch, so it drops into the extractor.
    table_path is the (int8, scale) .npy pair, or one table graph for a bundle before 0.4.0;
    head_path is the (fwd, bwd) pair, or one path for a bundle before the split; chunk
    applies to the pair only (the gate lowers it to force multiple chunks on small pages)."""
    opts = ort.SessionOptions()
    if threads:
        opts.intra_op_num_threads, opts.inter_op_num_threads = threads, 1

    def session(p):
        return ort.InferenceSession(str(p), opts, providers=["CPUExecutionProvider"])
    if isinstance(table_path, (tuple, list)):
        table_fn = _npy_table(*table_path)
    else:
        table = session(table_path)

        def table_fn(ids):
            return table.run(["out"], {"ids": ids})[0]
    if isinstance(head_path, (tuple, list)):
        head_fn = _split_head(*map(session, head_path), chunk)
    else:
        head = session(head_path)

        def head_fn(x):
            return head.run(["logits"], {"x": x[None]})[0][0]

    def infer_fn(page):
        emb = table_fn(page["ids"].astype(np.int64))                           # [T, H]
        x = pool(emb, page["members"])                                         # [n, H]
        if page.get("feats") is not None:
            x = np.concatenate([x, page["feats"].astype(np.float32)], 1)       # [n, H+K]
        logits = head_fn(x)                                                    # [n]
        return (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
    return infer_fn
