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
    """Token embeddings emb [T, H] -> per-block mean-pooled vectors [n, H]. A token-less
    block pools to zeros -- the numpy echo of core.model.pool (sum of nothing / 1)."""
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


def _npy_table_q4(q4_path, scale_path, min_path):
    """Memory-mapped packed unsigned int4-asym (uint8 [V, r/2], fp16 scale [V, 1],
    fp16 min [V, 1]) -> ids -> emb [len(ids), r] float32."""
    q4 = np.load(q4_path, mmap_mode="r")
    scale = np.load(scale_path, mmap_mode="r")
    vmin = np.load(min_path, mmap_mode="r")

    def run(ids):
        p = q4.take(ids, 0)
        emb = np.empty((len(ids), p.shape[1] * 2), dtype=np.float32)
        emb[:, 0::2] = p & 0x0F
        emb[:, 1::2] = p >> 4
        emb *= scale.take(ids, 0).astype(np.float32)
        emb += vmin.take(ids, 0).astype(np.float32)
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


def load_struct(table_paths, struct_path, head_paths, threads=None, chunk=CHUNK):
    """Load a 0.5.0+ StructNet + split BiGRU bundle (int4-asym mmap table + struct +
    split head ONNX graphs) -> infer_fn(page). Torch-free mirror of
    htmlsift.core.onnx_infer.load_struct."""
    opts = ort.SessionOptions()
    if threads:
        opts.intra_op_num_threads, opts.inter_op_num_threads = threads, 1
    table_fn = _npy_table_q4(*table_paths)
    struct_sess = ort.InferenceSession(str(struct_path), opts, providers=["CPUExecutionProvider"])
    fwd = ort.InferenceSession(str(head_paths[0]), opts, providers=["CPUExecutionProvider"])
    bwd = ort.InferenceSession(str(head_paths[1]), opts, providers=["CPUExecutionProvider"])
    head_fn = _split_head(fwd, bwd, chunk)

    def infer_fn(page):
        st = page["struct"]
        emb = table_fn(page["ids"].astype(np.int64))
        tvec = pool(emb, page["members"])
        svec = struct_sess.run(
            ["svec"],
            {"tags": st["tags"], "cls": st["cls"], "abc": st["abc"], "num": st["num"]},
        )[0]
        logits = head_fn(np.concatenate([tvec, svec], axis=-1))
        return (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
    return infer_fn


def load_struct_numpy(table_paths, head_npz_path, chunk=CHUNK):
    """Load a 0.5.0+ pure-NumPy StructNet + BiGRU bundle (int4-asym mmap table +
    fp16 .npz head) -> infer_fn(page). Mirrors htmlsift.core.numpy_infer.load_struct_numpy."""
    from htmlsift.core.numpy_infer import load_struct_numpy as _pkg_load
    return _pkg_load(table_paths, head_npz_path, chunk=chunk)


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
        x = pool(emb, page["members"])                                          # [n, H]
        if page.get("feats") is not None:
            x = np.concatenate([x, page["feats"].astype(np.float32)], 1)       # [n, H+K]
        logits = head_fn(x)                                                    # [n]
        return (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
    return infer_fn
