"""Generate teacher pseudo-labels (soft probabilities by default) and Feats ABC from
a Common Crawl pool directory using a trained encoder keeper, writing
vendors/neutral/data/distill/{blocks,feats}.jsonl (and optionally pushing to HF).

Run on Linux/WSL with libxml2 2.14.6:
    python tools/distill_label.py --pool <pool_dir>
    python tools/distill_label.py --pool <pool_dir> --push
"""
import argparse
import gzip
import io
import json
import os
import random
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlparse

import torch
from dotenv import load_dotenv
from htmlsift.core import render as cr
from htmlsift.core.features import apply_zscore, collect_features
from htmlsift.core.prep_page import prep_page
from htmlsift.extractor import THRESHOLD
from huggingface_hub import HfApi
from huggingface_hub.errors import RepositoryNotFoundError

from core.loader import build_infer, resolve_ckpt
from vendors.shared.arms import WINDOW

DEFAULT_CKPT = "neutral_v2/ckpt/311m-10-fABC_s0.pt"  # current HF keeper path
DEFAULT_REPO = "koivualeksi/htmlsift-annotations"
DEFAULT_PREFIX = "distill"
OUT_DIR = Path(__file__).resolve().parents[1] / "vendors" / "neutral" / "data" / "distill"
NEUTRAL_BLOCKS = Path(__file__).resolve().parents[1] / "vendors" / "neutral" / "data" / "blocks.jsonl"

DEFAULT_TYPE_CAPS = {
    "article": 2500,
    "listing": 2500,
    "product": 2500,
    "service": 2500,
    "thread": 2500,
    "other": 2500,
}


def _domain(url):
    host = (urlparse(url or "").hostname or "").lower()
    return host.removeprefix("www.")


def _neutral_eval_domains():
    if not NEUTRAL_BLOCKS.exists():
        return set()
    doms = set()
    with open(NEUTRAL_BLOCKS, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("fold") in ("val", "test") and r.get("url"):
                doms.add(_domain(r["url"]))
    return doms


def select_pages(pool_dir, type_caps, uniform_n, seed):
    types_path = pool_dir / "seed_types.jsonl"
    types = {}
    if types_path.exists():
        with open(types_path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                types[r["id"]] = r["type"]

    eval_doms = _neutral_eval_domains()
    rows = []
    skipped_eval = 0
    with open(pool_dir / "pages.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if _domain(r.get("url", "")) in eval_doms:
                skipped_eval += 1
                continue
            r["page_type"] = types.get(r["id"])
            rows.append(r)
    if skipped_eval:
        print(f"excluded {skipped_eval} pages matching neutral val/test domains", flush=True)

    rng = random.Random(seed)
    if uniform_n is not None:
        rng.shuffle(rows)
        return rows[:uniform_n]

    by_type = defaultdict(list)
    for r in rows:
        if r["page_type"] in type_caps:
            by_type[r["page_type"]].append(r)

    selected = []
    for pt, cap in type_caps.items():
        bucket = by_type[pt]
        # Balance across language groups within each page type via round-robin.
        by_grp = defaultdict(list)
        for r in bucket:
            by_grp[r.get("group", "unknown")].append(r)
        for g in by_grp.values():
            rng.shuffle(g)
        groups = sorted(by_grp)
        rng.shuffle(groups)
        picked = []
        while len(picked) < cap and any(by_grp[g] for g in groups):
            for g in groups:
                if by_grp[g] and len(picked) < cap:
                    picked.append(by_grp[g].pop())
        selected.extend(picked)
    rng.shuffle(selected)
    return selected


def pack_pool(pool_dir, selected, out_tar):
    """Bundle pages.jsonl (selected rows), seed_types.jsonl, and only the selected
    html/<id>.html.gz files into one tar.gz for transfer to a GPU machine."""
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    sel_ids = {r["id"] for r in selected}
    with tarfile.open(out_tar, "w:gz") as tf:
        pages_bytes = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected).encode("utf-8")
        info = tarfile.TarInfo("pages.jsonl")
        info.size = len(pages_bytes)
        tf.addfile(info, io.BytesIO(pages_bytes))

        types_path = pool_dir / "seed_types.jsonl"
        if types_path.exists():
            kept_t = []
            with open(types_path, encoding="utf-8") as f:
                for line in f:
                    if json.loads(line)["id"] in sel_ids:
                        kept_t.append(line)
            tb = "".join(kept_t).encode("utf-8")
            ti = tarfile.TarInfo("seed_types.jsonl")
            ti.size = len(tb)
            tf.addfile(ti, io.BytesIO(tb))

        for r in selected:
            gz = pool_dir / "html" / f"{r['id']}.html.gz"
            if gz.exists():
                tf.add(gz, arcname=f"html/{gz.name}")
    print(f"packed {len(selected)} pages -> {out_tar} ({out_tar.stat().st_size / 1e6:.1f} MB)",
          flush=True)


def push_hf(out_dir, repo_id, prefix=DEFAULT_PREFIX):
    load_dotenv()
    api = HfApi()
    try:
        info = api.repo_info(repo_id, repo_type="dataset")
        if not info.private:
            raise SystemExit(f"refusing to push to public dataset {repo_id}")
    except RepositoryNotFoundError:
        api.create_repo(repo_id, repo_type="dataset", private=True)
    for fn in ("blocks.jsonl", "feats.jsonl"):
        api.upload_file(
            path_or_fileobj=str(out_dir / fn),
            path_in_repo=f"{prefix}/{fn}" if prefix else fn,
            repo_id=repo_id,
            repo_type="dataset",
        )
    loc = f"{repo_id}/{prefix}" if prefix else repo_id
    print(f"pushed blocks.jsonl + feats.jsonl -> {loc}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pool", type=Path, required=True,
                    help="pool directory containing pages.jsonl and html/")
    ap.add_argument("--ckpt", default=DEFAULT_CKPT,
                    help="local ckpt path or $HF_MODELS_REPO-relative path")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--uniform", type=int, default=None,
                    help="sample N pages uniformly instead of stratified by page_type")
    ap.add_argument("--hard", action="store_true",
                    help="binarize teacher probabilities at 0.5 instead of saving soft labels")
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--pack", type=Path, default=None,
                    help="write a tar.gz of the selected pool subset (no GPU needed) and exit")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--push", action="store_true",
                    help="upload blocks.jsonl + feats.jsonl to private HF dataset")
    ap.add_argument("--repo", default=os.environ.get("HTMLSIFT_DISTILL_REPO", DEFAULT_REPO))
    ap.add_argument("--prefix", default=DEFAULT_PREFIX)
    args = ap.parse_args(argv)

    selected = select_pages(args.pool, DEFAULT_TYPE_CAPS, args.uniform, args.seed)
    print(f"selected {len(selected)} pages: {dict(Counter(r['page_type'] for r in selected))}",
          flush=True)
    if args.pack is not None:
        pack_pool(args.pool, selected, args.pack)
        return

    dev = torch.device(args.device)
    ck = resolve_ckpt(args.ckpt, dev)
    tok, infer, kind, cap = build_infer(ck, dev)
    if kind != "encoder":
        raise SystemExit(f"expected an encoder teacher ckpt, got {kind!r}")
    zstats = ck.get("zscore")
    feats_group = ck.get("feats")
    if feats_group and zstats is None:
        raise SystemExit("teacher ckpt uses feats but carries no zscore stats")

    args.out.mkdir(parents=True, exist_ok=True)
    kept = 0
    with (open(args.out / "blocks.jsonl", "w", encoding="utf-8") as fb,
          open(args.out / "feats.jsonl", "w", encoding="utf-8") as ff):
        for i, r in enumerate(selected, 1):
            gz = args.pool / "html" / f"{r['id']}.html.gz"
            if not gz.exists():
                continue
            html = gzip.decompress(gz.read_bytes()).decode("utf-8")
            root = cr.parse(html)
            lines, line_src = cr.render_tree(root)
            blocks = [ln.rstrip() for ln in lines if ln.strip()]
            if not blocks:
                continue
            fa = collect_features(lines, line_src, "ABC")
            fz = apply_zscore(fa, zstats) if feats_group else None
            page = prep_page(tok, blocks, WINDOW, cap=cap, feats=fz, tid=r["id"])
            probs = infer(page)
            labels = [int(p > THRESHOLD) for p in probs] if args.hard else [round(float(p), 5) for p in probs]
            fb.write(json.dumps({
                "track_id": r["id"],
                "page_type": r.get("page_type"),
                "group": r.get("group"),
                "lang": r.get("lang"),
                "blocks": blocks,
                "labels": labels,
            }, ensure_ascii=False) + "\n")
            ff.write(json.dumps({
                "track_id": r["id"],
                "feats": fa.round(4).tolist(),
            }) + "\n")
            kept += 1
            if i % 500 == 0:
                print(f"  {i}/{len(selected)} ({kept} kept)", flush=True)

    print(f"wrote {kept} pages -> {args.out}", flush=True)
    if args.push:
        push_hf(args.out, args.repo, prefix=args.prefix)


if __name__ == "__main__":
    main()
