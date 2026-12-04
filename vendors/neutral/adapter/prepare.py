"""
End-to-end neutral data preparation: acquire -> blocks.

Downloads the pinned snapshot of the private htmlsift annotations dataset (2,035
neutral pages) into data/raw/, verifies the whole-tree manifest sha256,
and renders/gates blocks into data/blocks.jsonl.

    python vendors/neutral/adapter/prepare.py
"""
from pathlib import Path

from huggingface_hub import snapshot_download

from vendors.neutral.adapter import blocks
from vendors.shared.acquire import manifest_sha256

REPO_ID = "koivualeksi/htmlsift-annotations"
REPO_TYPE = "dataset"
REVISION = "230fb1caf76c9c937827425d20d14b8c87dd4cbe"
DATA = Path(__file__).resolve().parents[1] / "data"
RAW = DATA / "raw"

N_PAGES = 2035
MANIFEST_SHA256 = "487ff234e954d460fd700710ea141a9149f392d37f0907116d865c7ba80c4352"


def acquire() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        REPO_ID,
        repo_type=REPO_TYPE,
        revision=REVISION,
        local_dir=str(RAW),
        allow_patterns=["pages/*.json", "html/*.html.gz"],
    )
    pages = sorted((RAW / "pages").glob("*.json"))
    html = sorted((RAW / "html").glob("*.html.gz"))
    if len(pages) != N_PAGES or len(html) != N_PAGES:
        raise SystemExit(f"expected {N_PAGES} pages + html, got {len(pages)} + {len(html)}")
    page_ids = {p.stem for p in pages}
    html_ids = {h.name.removesuffix(".html.gz") for h in html}
    if page_ids != html_ids:
        raise SystemExit(f"{len(page_ids ^ html_ids)} unpaired page/html files")
    got = manifest_sha256(pages + html, RAW)
    if MANIFEST_SHA256 is None:
        print(f"record  manifest sha256={got}")
    elif got != MANIFEST_SHA256:
        raise SystemExit(f"manifest sha256 mismatch: {got} != {MANIFEST_SHA256}")
    else:
        print(f"ok      {N_PAGES} pages at {REVISION[:12]}")


def main() -> None:
    print("\n=== acquire ===", flush=True)
    acquire()
    print("\n=== blocks ===", flush=True)
    blocks.main([])
    print("\nneutral data prep complete: data/blocks.jsonl")


if __name__ == "__main__":
    main()
