"""Prune a HuggingFace BPE tokenizer.json to a target vocabulary size while preserving
byte-fallback coverage and BPE merge-ancestor closure.

Generic and corpus-agnostic: pass token frequency counts (e.g. balanced across languages)
and the source tokenizer.json; writes a pruned tokenizer.json(.gz) plus `old_ids.npy`
mapping new token IDs -> original token IDs so an already-trained embedding table can be
sliced directly without retraining.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

CORE_SPECIALS = frozenset({"<pad>", "<eos>", "<bos>", "<unk>", "<mask>"})


def prune_bpe_tokenizer(
    src_tokenizer_path,
    token_counts,
    target_vocab,
    out_dir,
    *,
    keep_specials=CORE_SPECIALS,
):
    """Prune BPE tokenizer at `src_tokenizer_path` to ~`target_vocab` tokens.

    `token_counts` maps original token id -> frequency count. Keeps `keep_specials`,
    all 256 byte-fallback tokens (`<0x00>`..`<0xFF>`), and top-ranked tokens together
    with their BPE merge ancestors so every kept token remains reachable. Drops unused
    `<unused*>` added tokens and any merge whose inputs or output were dropped.

    Writes `tokenizer.json`, `tokenizer.json.gz`, and `old_ids.npy` under `out_dir`.
    Returns `(vocab_size, n_merges, old_ids)`.
    """
    src = Path(src_tokenizer_path)
    raw_bytes = gzip.decompress(src.read_bytes()) if src.suffix == ".gz" else src.read_bytes()
    raw = json.loads(raw_bytes)
    model = raw["model"]
    if model.get("type") != "BPE":
        raise ValueError(f"prune_bpe_tokenizer requires a BPE tokenizer, got {model.get('type')!r}")

    orig_vocab = model["vocab"]
    orig_merges = model["merges"]
    merges_are_str = bool(orig_merges) and isinstance(orig_merges[0], str)
    merges_pairs = [tuple(m.split(" ")) if merges_are_str else tuple(m) for m in orig_merges]

    first_merge = {}
    for a, b in merges_pairs:
        ab = a + b
        if ab not in first_merge and ab in orig_vocab:
            first_merge[ab] = (a, b)

    mandatory = {
        t for t in orig_vocab
        if t in keep_specials or (t.startswith("<0x") and t.endswith(">") and len(t) == 6)
    }

    ranked = sorted(
        (t for t in orig_vocab if t not in mandatory and not t.startswith("<unused")),
        key=lambda t: (-token_counts.get(orig_vocab[t], 0), orig_vocab[t]),
    )

    kept = set(mandatory)
    for tok_str in ranked:
        if len(kept) >= target_vocab:
            break
        stack = [tok_str]
        while stack:
            cur = stack.pop()
            if cur in kept or cur not in orig_vocab:
                continue
            kept.add(cur)
            if cur in first_merge:
                a, b = first_merge[cur]
                if a not in kept:
                    stack.append(a)
                if b not in kept:
                    stack.append(b)

    kept_sorted = sorted(kept, key=lambda t: orig_vocab[t])
    new_vocab = {t: i for i, t in enumerate(kept_sorted)}
    old_ids = np.array([orig_vocab[t] for t in kept_sorted], dtype=np.int64)
    new_merges = [
        f"{a} {b}" if merges_are_str else [a, b]
        for a, b in merges_pairs
        if a in new_vocab and b in new_vocab and (a + b) in new_vocab
    ]
    new_added = [
        {**at, "id": new_vocab[at["content"]]}
        for at in raw.get("added_tokens", [])
        if at["content"] in new_vocab
    ]

    out_raw = dict(raw)
    out_raw["added_tokens"] = new_added
    out_raw["model"] = dict(model)
    out_raw["model"]["vocab"] = new_vocab
    out_raw["model"]["merges"] = new_merges
    if out_raw.get("post_processor") and "special_tokens" in out_raw["post_processor"]:
        pp = json.loads(json.dumps(out_raw["post_processor"]))
        for sv in pp["special_tokens"].values():
            sv["ids"] = [new_vocab[t] for t in sv["tokens"]]
        out_raw["post_processor"] = pp

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plain_bytes = json.dumps(out_raw, ensure_ascii=False).encode("utf-8")
    (out_dir / "tokenizer.json").write_bytes(plain_bytes)
    with open(out_dir / "tokenizer.json.gz", "wb") as f, \
            gzip.GzipFile(filename="", mode="wb", compresslevel=9, fileobj=f, mtime=0) as gz:
        gz.write(plain_bytes)
    np.save(out_dir / "old_ids.npy", old_ids)
    return len(new_vocab), len(new_merges), old_ids
