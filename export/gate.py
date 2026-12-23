"""Parity gate for the mini artifact: the built ONNX graphs, run through the shipped
export/infer.load_mini forward, must reproduce the torch mini bit-for-bit or the build
does not ship. Value-independent -- random ids / block membership / features are a
complete check (the tests/gate/test_pool rationale), so no corpus is needed. §4.

parity() returns (flips, n, max_dp); the caller decides -- release.py refuses to push on
any flip, tests/gate/test_onnx_parity.py asserts zero. Runs the SHIPPED forward (load_mini),
not a re-implementation, so it gates exactly what production runs. parity_pages() is the
same comparison over a board's real prepared pages. The split head is gated at the shipped
CHUNK and at a small one, so chunk edges are crossed on every page; the CLI builds a
keeper's bundle and runs both, the record behind the published parity claim:

    python -m export.gate wmb/ckpt/<arm>_s<seed>.pt --benchmark wmb --fold test
"""
import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from core.model import infer_table_page
from core.struct_head import (
    N_ABC,
    STRUCT_CLS_BUCKETS,
    STRUCT_CLS_WORDS,
    STRUCT_N_TAGS,
    STRUCT_NUM_DIM,
    STRUCT_PATH,
    infer_struct_page,
)
from export.infer import CHUNK, load_mini, load_struct, load_struct_numpy


def _compare(infer_fn, emb, head, pages):
    """(flips at 0.5, blocks, max |dp|) of the shipped forward against the torch reference."""
    dev = torch.device("cpu")
    flips = n = 0
    max_dp = 0.0
    for page in pages:
        pt = infer_table_page(emb, head, page, dev)      # torch reference
        pf = infer_fn(page)                              # shipped onnx forward
        flips += int(((pt >= 0.5) != (pf >= 0.5)).sum())
        n += len(pt)
        max_dp = max(max_dp, float(np.abs(pt - pf).max(initial=0.0)))
    return flips, n, max_dp


def _random_page(rng, V, K, T, nb):
    ids = rng.integers(0, V, T).astype(np.int64)
    members = [[] for _ in range(nb)]
    for t in range(T):                              # ascending within block; some empty
        members[int(rng.integers(nb))].append(t)
    feats = rng.standard_normal((nb, K)).astype(np.float32)
    return {"ids": ids, "members": members, "feats": feats}


def _random_pages(V, K, trials, seed):
    """`trials` small pages (1-40 blocks), then one of 2*CHUNK+1 blocks, so the split head
    crosses chunk edges at the shipped chunk size too."""
    rng = np.random.default_rng(seed)
    for _ in range(trials):
        yield _random_page(rng, V, K, int(rng.integers(20, 500)), int(rng.integers(1, 40)))
    yield _random_page(rng, V, K, 3 * CHUNK, 2 * CHUNK + 1)


def parity(table_p, head_p, emb, head, d_in, trials=20, seed=0, chunk=CHUNK):
    """Compare the built graphs (via load_mini) against the torch reference (emb, head)
    over random pages; return (flips, n, max_dp) at the 0.5 threshold. emb/head are the
    references build.py returned -- the int8 (or low-rank) embedder and the head. head_p is
    the split (fwd, bwd) pair or a single head graph; chunk is load_mini's."""
    V, H = emb.tok.weight.shape
    return _compare(load_mini(table_p, head_p, chunk=chunk), emb, head,
                    _random_pages(V, d_in - H, trials, seed))


def parity_pages(table_p, head_p, emb, head, pages, chunk=CHUNK):
    """parity() over real prepared pages (ids, members, feats); returns (flips, n, max_dp)."""
    return _compare(load_mini(table_p, head_p, chunk=chunk), emb, head, pages)


def _compare_struct(infer_fn, emb, head, pages):
    """(flips at 0.5, blocks, max |dp|) of the StructNet + BiGRU ONNX forward against torch."""
    dev = torch.device("cpu")
    flips = n = 0
    max_dp = 0.0
    for page in pages:
        pt = infer_struct_page(emb, head, page, dev)
        pf = infer_fn(page)
        flips += int(((pt >= 0.5) != (pf >= 0.5)).sum())
        n += len(pt)
        max_dp = max(max_dp, float(np.abs(pt - pf).max(initial=0.0)))
    return flips, n, max_dp


def _random_struct_page(rng, V, T, nb):
    ids = rng.integers(0, V, T).astype(np.int64)
    members = [[] for _ in range(nb)]
    for t in range(T):
        members[int(rng.integers(nb))].append(t)
    tags = rng.integers(0, STRUCT_N_TAGS, (nb, STRUCT_PATH)).astype(np.int64)
    cls = rng.integers(0, STRUCT_CLS_BUCKETS, (nb, STRUCT_PATH, STRUCT_CLS_WORDS)).astype(np.int64)
    abc = rng.standard_normal((nb, N_ABC)).astype(np.float32)
    num = rng.standard_normal((nb, STRUCT_NUM_DIM)).astype(np.float32)
    return {
        "ids": ids,
        "members": members,
        "struct": {"tags": tags, "cls": cls, "abc": abc, "num": num},
    }


def _random_struct_pages(V, trials, seed):
    """1-block edge case, `trials` small pages (1-40 blocks), and one page of 2*CHUNK+1
    blocks so split-head chunk edges are exercised at CHUNK too."""
    rng = np.random.default_rng(seed)
    yield _random_struct_page(rng, V, 10, 1)
    for _ in range(trials):
        yield _random_struct_page(rng, V, int(rng.integers(20, 500)), int(rng.integers(1, 40)))
    yield _random_struct_page(rng, V, 3 * CHUNK, 2 * CHUNK + 1)


def parity_struct(table_p, struct_p, head_p, emb, head, trials=20, seed=0, chunk=CHUNK):
    """Compare the built StructNet + split BiGRU graphs (via load_struct) against the
    torch reference (emb, head) over random pages + 2*CHUNK+1; return (flips, n, max_dp)."""
    V = emb.tok.weight.shape[0]
    return _compare_struct(
        load_struct(table_p, struct_p, head_p, chunk=chunk),
        emb, head, _random_struct_pages(V, trials, seed),
    )


def parity_struct_pages(table_p, struct_p, head_p, emb, head, pages, chunk=CHUNK):
    """parity_struct() over real prepared pages; returns (flips, n, max_dp)."""
    return _compare_struct(
        load_struct(table_p, struct_p, head_p, chunk=chunk),
        emb, head, pages,
    )


def parity_struct_numpy(table_p, head_npz_p, emb, head, trials=20, seed=0, chunk=CHUNK):
    """Compare the pure-NumPy fp16 StructNet + BiGRU bundle against the torch reference
    (emb, head) over random pages + 2*CHUNK+1; return (flips, n, max_dp)."""
    V = emb.tok.weight.shape[0]
    return _compare_struct(
        load_struct_numpy(table_p, head_npz_p, chunk=chunk),
        emb, head, _random_struct_pages(V, trials, seed),
    )


def parity_struct_numpy_pages(table_p, head_npz_p, emb, head, pages, chunk=CHUNK):
    """parity_struct_numpy() over real prepared pages; returns (flips, n, max_dp)."""
    return _compare_struct(
        load_struct_numpy(table_p, head_npz_p, chunk=chunk),
        emb, head, pages,
    )


def main(argv=None):
    from core.loader import resolve_ckpt
    from export.build import build_mini
    from vendors.shared import bench_ops
    from vendors.shared.arms import WINDOW
    from vendors.shared.benchmark import load_benchmark
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", help="table keeper, local path or models-repo relative")
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--fold", default="test")
    a = ap.parse_args(argv)
    ck = resolve_ckpt(a.ckpt, torch.device("cpu"))
    with tempfile.TemporaryDirectory() as tmp:
        table_p, head_p, emb, head, d_in = build_mini(ck, tmp)
        sizes = " | ".join(f"{p.name} {p.stat().st_size / 1e6:.1f} MB"
                           for p in sorted(Path(tmp).iterdir()))
        print(f"built {sizes} (d_in {d_in})", flush=True)
        flips = 0
        for chunk in (CHUNK, 16):                   # 16: every small page spans chunks
            f, n, dp = parity(table_p, head_p, emb, head, d_in, chunk=chunk)
            print(f"random, chunk {chunk}: {f}/{n} flips, max |dp| {dp:.1e}", flush=True)
            flips += f
        bench = load_benchmark(a.benchmark)
        pages = bench.build_pages(AutoTokenizer.from_pretrained(ck["model"]), a.fold, WINDOW,
                                  feats=bench_ops.carried_features(bench, ck))
        rflips = 0
        for chunk in (CHUNK, 256):
            f, rn, rdp = parity_pages(table_p, head_p, emb, head, pages, chunk=chunk)
            print(f"{a.benchmark} {a.fold}, chunk {chunk}: {f}/{rn} flips over {len(pages)} "
                  f"pages, max |dp| {rdp:.1e}", flush=True)
            rflips += f
    if flips or rflips:
        raise SystemExit("ONNX parity FAILED")


if __name__ == "__main__":
    main()
