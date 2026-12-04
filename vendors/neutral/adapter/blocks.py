"""
Neutral annotated seed pages -> blocks.jsonl (+ optional feats.jsonl).

Each record carries the blocks htmlsift rendered when it was labelled, and its labels
are aligned to those blocks. The page is re-rendered here on htmlsift's inference path
(parse, render_tree with render_hidden=False, rstripped non-empty lines); a page whose
render differs from the stored blocks is dropped and counted, never realigned, because
realigning would attach labels to text the annotator did not see.

Raises unless libxml2 matches each record's own render version: libxml2 2.14 renders
different lines from the Windows wheels, so run this in WSL/Linux.

    python vendors/neutral/adapter/blocks.py [--feats ABC]
"""
import argparse
import gzip
import hashlib
import json
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

from htmlsift.core import render as cr
from htmlsift.core.features import collect_features
from lxml import etree

NEUTRAL = Path(__file__).resolve().parents[1]
DATA = NEUTRAL / "data"
RAW = DATA / "raw"
BLOCKS = DATA / "blocks.jsonl"
FEATS = DATA / "feats.jsonl"
LIBXML2 = ".".join(map(str, etree.LIBXML_VERSION))
FOLDS = ("train", "val", "test")


def _tag(reasons, prefix, tid):
    """Extract the unique '<prefix>:<value>' entry from rec['reasons']."""
    pre = f"{prefix}:"
    hits = [r[len(pre):] for r in reasons if isinstance(r, str) and r.startswith(pre)]
    if len(hits) != 1 or not hits[0]:
        raise ValueError(f"{tid}: expected exactly one {prefix}:* tag in reasons, got {hits!r}")
    return hits[0]


def render_page(html, feats=None):
    """html -> blocks, or (blocks, feats [n_blocks, K]) when feats is given."""
    root = cr.parse(html)
    lines, line_src = cr.render_tree(root)
    blocks = [ln.rstrip() for ln in lines if ln.strip()]
    if feats is None:
        return blocks
    fa = collect_features(lines, line_src, feats)
    assert fa.shape[0] == len(blocks), (fa.shape[0], len(blocks))
    return blocks, fa


def check_record(rec, html, feats=None):
    """(blocks, labels, fa_or_None, meta) when the re-render equals the stored blocks,
    else None. A malformed record raises: those are dataset bugs, not render drift."""
    tid = rec["id"]
    if hashlib.sha256(html.encode("utf-8")).hexdigest() != rec["html_sha256"]:
        raise ValueError(f"{tid}: html does not match html_sha256")
    if rec["render"]["libxml2"] != LIBXML2:
        raise ValueError(f"{tid}: labelled under libxml2 {rec['render']['libxml2']}, "
                         f"running {LIBXML2}")
    if len(rec["labels"]) != len(rec["blocks"]) or set(rec["labels"]) - {0, 1}:
        raise ValueError(f"{tid}: labels are not a 0/1 list parallel to blocks")
    fold = _tag(rec.get("reasons", ()), "seed_fold", tid)
    if fold not in FOLDS:
        raise ValueError(f"{tid}: unknown seed_fold {fold!r}; expected one of {FOLDS}")
    group = _tag(rec.get("reasons", ()), "group", tid)
    lang = _tag(rec.get("reasons", ()), "lang", tid)
    page_type = rec.get("page_type")
    if not isinstance(page_type, str) or not page_type:
        raise ValueError(f"{tid}: missing page_type")
    out = render_page(html, feats)
    blocks, fa = out if feats is not None else (out, None)
    if blocks != rec["blocks"]:
        return None
    meta = {"fold": fold, "page_type": page_type, "group": group, "lang": lang,
            "url": rec.get("url", "")}
    return blocks, rec["labels"], fa, meta


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default=None,
                    help="feature groups to gather on the same render (e.g. ABC); "
                         "writes feats.jsonl. Omit to skip the feature pass.")
    args = ap.parse_args(argv)

    recs = [json.loads(p.read_text(encoding="utf-8"))
            for p in sorted((RAW / "pages").glob("*.json"))]
    if not recs:
        raise SystemExit(f"no page records under {RAW / 'pages'}; run prepare.py first")

    kept, dropped = 0, []
    by_fold = Counter()
    with (open(BLOCKS, "w", encoding="utf-8") as fb,
          open(FEATS, "w", encoding="utf-8") if args.feats else nullcontext() as ffeat):
        for rec in recs:
            html = gzip.decompress(
                (RAW / "html" / f"{rec['id']}.html.gz").read_bytes()
            ).decode("utf-8")
            out = check_record(rec, html, args.feats)
            if out is None:
                dropped.append(rec["id"])
                continue
            blocks, labels, fa, meta = out
            fb.write(json.dumps({
                "track_id": rec["id"],
                **meta,
                "blocks": blocks,
                "labels": labels,
            }, ensure_ascii=False) + "\n")
            if ffeat is not None:
                ffeat.write(json.dumps({
                    "track_id": rec["id"],
                    "feats": fa.round(4).tolist(),
                }) + "\n")
            kept += 1
            by_fold[meta["fold"]] += 1

    print(f"{BLOCKS.name}: {kept}/{len(recs)} pages kept, {len(dropped)} dropped on render "
          f"mismatch (libxml2 {LIBXML2}); folds={dict(sorted(by_fold.items()))}")
    if dropped:
        print(f"  dropped: {dropped}")
    if args.feats:
        print(f"  {FEATS.name}: features [{args.feats}] on the same render")


if __name__ == "__main__":
    main()
