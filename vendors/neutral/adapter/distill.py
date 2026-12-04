"""neutral-distill: teacher pseudo-labeled pages as extra training pages for the neutral
board's train fold. Acquire downloads blocks.jsonl and feats.jsonl into
vendors/neutral/data/distill/ from koivualeksi/htmlsift-annotations (distill/);
build_pages and load_features hand the table trainer pages and features in the shapes it
consumes. Train-only: they carry no eval references, so they can never select or score
a model.

Features are z-scored by the host board's train-fold stats, the yardstick the saved
ckpt carries, so adding pages never moves the host's own normalization.

    python -m vendors.neutral.adapter.distill
"""
import json
import os
import shutil
from pathlib import Path

from dotenv import load_dotenv
from htmlsift.core.features import apply_zscore
from huggingface_hub import hf_hub_download

from core.training import group_columns, train_page
from vendors.shared import bench_ops

DEFAULT_REPO = "koivualeksi/htmlsift-annotations"
DEFAULT_PREFIX = os.environ.get("HTMLSIFT_DISTILL_PREFIX", "distill")
DATA = Path(__file__).resolve().parents[1] / "data"
DISTILL = DATA / "distill"
BLOCKS = DISTILL / "blocks.jsonl"
FEATS = DISTILL / "feats.jsonl"
NEUTRAL_BLOCKS = DATA / "blocks.jsonl"


def acquire(repo_id=None, revision=None, prefix=DEFAULT_PREFIX) -> None:
    load_dotenv()
    repo = repo_id or os.environ.get("HTMLSIFT_DISTILL_REPO", DEFAULT_REPO)
    rev = revision or os.environ.get("HTMLSIFT_DISTILL_REV") or None
    DISTILL.mkdir(parents=True, exist_ok=True)
    for fn in ("blocks.jsonl", "feats.jsonl"):
        remote = f"{prefix}/{fn}" if prefix else fn
        cached = hf_hub_download(repo, remote, repo_type="dataset", revision=rev)
        shutil.copy2(cached, DISTILL / fn)

    n = sum(1 for _ in open(BLOCKS, encoding="utf-8"))
    print(f"ok      {n} pseudo-labeled pages from {repo}/{prefix}" + (f"@{rev[:12]}" if rev else ""))


def _neutral_tids():
    if not NEUTRAL_BLOCKS.exists():
        return set()
    with open(NEUTRAL_BLOCKS, encoding="utf-8") as f:
        return {json.loads(line)["track_id"] for line in f}


def build_pages(tok, window, limit=None):
    skip = _neutral_tids()
    with open(BLOCKS, encoding="utf-8") as f:
        recs = [json.loads(line) for line in f]
    kept = [r for r in recs if r["blocks"] and r["track_id"] not in skip]
    if len(kept) < len(recs):
        print(f"neutral-distill: skipped {len(recs) - len(kept)} pages already in neutral",
              flush=True)
    return [train_page(tok, r["track_id"], r["blocks"], r["labels"], window)
            for r in kept][:limit]


def load_features(stats, group):
    """(raw, z-scored) for a group, z-scored on the FULL layout by the host board's
    stats (idx, mean, std) and then sliced -- as bench_ops.load_features shapes them."""
    cols = group_columns(group)
    full = bench_ops.raw_features(FEATS)
    return ({t: a[:, cols] for t, a in full.items()},
            {t: apply_zscore(a, stats)[:, cols] for t, a in full.items()})


if __name__ == "__main__":
    acquire()
