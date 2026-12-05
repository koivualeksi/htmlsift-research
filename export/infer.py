"""Torch-free onnxruntime forward for the mini artifact (int8 table + BiGRU head).

Mirrors core.model.infer_table_page -- embed, mean-pool by block membership, concat
features, head, sigmoid -- through the graphs export/build.py builds. The head is either
the split pair (head_fwd + head_bwd, swept over the page in chunks, so peak memory follows
CHUNK rather than page length) or the single graph of bundles before the split. This is the
SHIPPED forward: the bench extractor, the parity gate, and the production runtime all
call load_mini, and `pool` is the single numpy mirror of core.model.pool they share.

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
    """The mini graphs -> infer_fn(page) -> per-block probs (np.float32): the same
    (page -> probs) contract as build_infer's table branch, so it drops into the extractor.
    head_path is the (fwd, bwd) pair, or one path for a bundle before the split; chunk
    applies to the pair only (the gate lowers it to force multiple chunks on small pages)."""
    opts = ort.SessionOptions()
    if threads:
        opts.intra_op_num_threads, opts.inter_op_num_threads = threads, 1

    def session(p):
        return ort.InferenceSession(str(p), opts, providers=["CPUExecutionProvider"])
    table = session(table_path)
    if isinstance(head_path, (tuple, list)):
        head_fn = _split_head(*map(session, head_path), chunk)
    else:
        head = session(head_path)

        def head_fn(x):
            return head.run(["logits"], {"x": x[None]})[0][0]

    def infer_fn(page):
        emb = table.run(["out"], {"ids": page["ids"].astype(np.int64)})[0]     # [T, H]
        x = pool(emb, page["members"])                                         # [n, H]
        if page.get("feats") is not None:
            x = np.concatenate([x, page["feats"].astype(np.float32)], 1)       # [n, H+K]
        logits = head_fn(x)                                                    # [n]
        return (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
    return infer_fn
