#!/usr/bin/env bash
# Colab-side bootstrap: creates a Python 3.13 venv with torch cu128 + editable repo,
# runs spec checks, builds requested boards (with optional Drive cache), and verifies
# the WMB serialize-vs-blocks render invariant.
#
# Expected env:
#   BOARDS         space-separated board names (e.g. "wmb" or "neutral")
#   CHECK          optional args for python (e.g. "-m trainers.train experiments/x.yaml --check")
#   EXTRA          optional "neutral-distill" to acquire neutral distill pages
#   VENV_DIR       optional venv path (default: /content/venv)
#   DRIVE_CACHE    optional Drive cache root (e.g. /content/drive/MyDrive/htmlsift-cache)
set -euo pipefail

REPO_DIR="${REPO_DIR:-$(pwd)}"
VENV_DIR="${VENV_DIR:-/content/venv}"
PYBIN="$VENV_DIR/bin/python"

export HF_HUB_ENABLE_HF_TRANSFER=0

cd "$REPO_DIR"
pip install -q --no-cache-dir uv
uv venv --clear "$VENV_DIR" --python 3.13
uv pip install -q --python "$PYBIN" --no-cache torch==2.11.0 \
    --index-url https://download.pytorch.org/whl/cu128
uv pip install -q --python "$PYBIN" --no-cache -e ".[repro,train]"

"$PYBIN" -c "import os, sys, torch, lxml.etree as e; assert os.environ.get('ALLOW_CPU') == '1' or torch.cuda.is_available(), 'no CUDA'; dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'; print('python', sys.version.split()[0], '| torch', torch.__version__, dev, '| libxml2', e.LIBXML_VERSION)"

if [ -n "${CHECK:-}" ]; then
    # shellcheck disable=SC2086 -- CHECK is intentionally word-split.
    "$PYBIN" $CHECK
fi

HTMLSIFT_VER=$("$PYBIN" -c "import importlib.metadata as m; print(m.version('htmlsift'))")
CACHE_BASE=""
if [ -n "${DRIVE_CACHE:-}" ]; then
    CACHE_BASE="$DRIVE_CACHE/htmlsift-$HTMLSIFT_VER"
    mkdir -p "$CACHE_BASE"
fi

for board in ${BOARDS:-}; do
    echo "--- prep $board ---"
    DATA_DIR="$REPO_DIR/vendors/$board/data"
    if [ -n "$CACHE_BASE" ] && [ -d "$CACHE_BASE/$board" ]; then
        echo "restoring $board data from Drive cache ($CACHE_BASE/$board)"
        rm -rf "$DATA_DIR"
        cp -a "$CACHE_BASE/$board" "$DATA_DIR"
    else
        feats=ABC; if [ "$board" = wmb ]; then feats=ABCDE; fi
        "$PYBIN" "vendors/$board/adapter/prepare.py"
        "$PYBIN" "vendors/$board/adapter/blocks.py" --feats "$feats"
        if [ -f "vendors/$board/adapter/labels.py" ]; then
            "$PYBIN" "vendors/$board/adapter/labels.py"
        fi
        if [ -n "$CACHE_BASE" ]; then
            echo "saving $board data to Drive cache ($CACHE_BASE/$board)"
            cp -a "$DATA_DIR" "$CACHE_BASE/$board"
        fi
    fi
done

case " ${BOARDS:-} " in *" wmb "*)
"$PYBIN" - <<'PY'
import sys
sys.path.insert(0, "vendors/wmb/adapter")
import serialize, eval as ev
n = bad = 0
for fold in ("val", "test"):
    ids = ev.fold_ids(fold)
    blk, pages = ev.load_blocks(ids), ev.load_pages(ids)
    for tid, b in blk.items():
        if not b["blocks"]:
            continue
        n += 1
        try:
            serialize.prepare(pages[tid]["html"], pages[tid].get("url", ""), len(b["blocks"]))
        except AssertionError as e:
            bad += 1
            print("MISMATCH", tid, e)
print(f"serialize-vs-blocks: {n - bad}/{n} match (val+test)")
assert bad == 0, f"{bad} pages diverge -- Linux build inconsistent, do NOT run"
PY
;; esac

if [ "${EXTRA:-}" = neutral-distill ]; then
    "$PYBIN" -m vendors.neutral.adapter.distill
fi

echo "=== colab setup complete ==="
