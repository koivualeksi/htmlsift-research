"""Assemble and publish the shipped model *bundles* to the public release repo
(koivualeksi/htmlsift-release).

Torch-side and human-run: the production package never runs this, it downloads the pinned
bundle and (for mini) runs onnxruntime. A "bundle" is exactly the directory the package's
runtime loads -- the layout htmlsift/_artifacts.py hard-codes as <mode>/<file>:

    mini/  mini-table-{int8,scale}.npy  mini-head-fABC-{fwd,bwd}.onnx  tokenizer.json(.gz)  manifest.json
    base/  config.json  weights.pt  tokenizer.json(.gz)  manifest.json

From 0.4.0 mini's table ships as two .npy arrays the runtime memory-maps and its head as
its two stateful directions; earlier bundles carry mini-table-int8.onnx and one
mini-head-fABC.onnx. Each package version pins its bundle's commit, so it always meets its
own format; a local bundle dir is told apart by which files exist.

The package (0.3.0+) reads tokenizer.json.gz and falls back to the plain file, so both ship.

    python tools/release.py mini            # build + gate the mini bundle under data/bundles/mini
    python tools/release.py mini --push     # + upload it to mini/
    python tools/release.py base            # bake + self-check the base bundle
    python tools/release.py base --push     # + upload it to base/

Run it from an editable install of this repo (pip install -e ".[repro,train,bench]"): a plain
checkout has no import path to core/ and export/ from tools/.

The manifest schema is intentionally duplicated here rather than imported from the package:
the two repos stay decoupled (research imports nothing from htmlsift). Keep the fields in sync
with htmlsift.Manifest by hand -- they are few and stable (mode, feats, hidden, window, cap,
zscore, source). `source` stamps which keeper + research commit a bundle came from, so a
published htmlsift version is traceable back to a trained model; the package ignores it.

mini (torch-free int8 table + BiGRU head) is gated by export/gate.py before any push -- the
built graphs must reproduce torch bit-for-bit (0 flips), at the shipped chunk and a small
one. base ships the native-torch flagship, baked into a self-contained bundle so the
runtime never pulls granite. Not a runtime import.
"""
import argparse
import gzip
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch
from dotenv import load_dotenv
from htmlsift.core.features import feature_dim
from huggingface_hub import hf_hub_download, upload_folder
from transformers import AutoConfig

from core.loader import resolve_ckpt
from core.model import build_encoder, build_head
from export.build import build_mini, build_struct, build_struct_numpy
from export.gate import parity, parity_struct, parity_struct_numpy
from export.infer import CHUNK

RELEASE_REPO = "koivualeksi/htmlsift-release"
# 0.4.0 neutral policy (zero-shot across WMB, WCXB, DAnIEL)
MINI_BOARD, MINI_ARM, MINI_SEED = (
    "neutral", "311m-table+neutral_distill1-ew0.5-bigru-fABC-pw1-nb1-pf4-ema0.999-r128", 0)
BASE_BOARD, BASE_ARM, BASE_SEED = "neutral_v2", "311m-10-fABC", 0
DEFAULT_BACKBONE = "ibm-granite/granite-embedding-311m-multilingual-r2"
WINDOW = 8192                                       # training window (arms.WINDOW); manifest schema
ROOT = Path(__file__).resolve().parents[1]


def _write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def _write_tokenizer(model, out, tokenizer_dir=None):
    """tokenizer.json plus a byte-reproducible tokenizer.json.gz (mtime 0, no name in the
    header), so rebuilding an unchanged bundle uploads nothing new. When tokenizer_dir is
    given, reads the pre-built (e.g. pruned) tokenizer.json(.gz) from that directory."""
    plain = out / "tokenizer.json"
    if tokenizer_dir is not None:
        tdir = Path(tokenizer_dir)
        gz_src = tdir / "tokenizer.json.gz"
        plain_src = tdir / "tokenizer.json"
        raw = gzip.decompress(gz_src.read_bytes()) if gz_src.exists() else plain_src.read_bytes()
        plain.write_bytes(raw)
    else:
        shutil.copyfile(hf_hub_download(model, "tokenizer.json"), plain)
    with open(out / "tokenizer.json.gz", "wb") as f, \
            gzip.GzipFile(filename="", mode="wb", compresslevel=9, fileobj=f, mtime=0) as gz:
        gz.write(plain.read_bytes())


def _provenance(keeper_ref):
    """{keeper, research_commit} stamped into the manifest -- the promotion record. Never
    fails a build: an unknown commit (e.g. not a git checkout) is recorded as None.
    Absolute local paths are reduced to basename so host paths never leak into a bundle."""
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    except (OSError, subprocess.SubprocessError):
        sha = None
    ref = Path(keeper_ref).name if Path(keeper_ref).is_absolute() else str(keeper_ref)
    return {"keeper": ref, "research_commit": sha}


def _push_bundle(local_dir, mode, label=None):
    """Replace <mode>/ in the release repo with the bundle dir (one commit). upload_folder
    sends every file under local_dir, so local_dir must hold exactly the bundle -- cmd_* wipe
    and rebuild it first. delete_patterns drops the remote files the bundle no longer has
    (a format change renames files), so the commit holds exactly this bundle; earlier
    bundles stay at the commits their package versions pin."""
    if label is None:
        label = f"{MINI_ARM} s{MINI_SEED}" if mode == "mini" else f"{BASE_ARM} s{BASE_SEED}"
    upload_folder(folder_path=str(local_dir), path_in_repo=mode, repo_id=RELEASE_REPO,
                  repo_type="model", commit_message=f"{mode} bundle: {label}",
                  delete_patterns="*")
    print(f"pushed {mode}/ bundle", flush=True)


def _zscore_dict(z):
    mean, std = (z["mean"], z["std"]) if isinstance(z, dict) else (z[1], z[2])
    return {"mean": [float(x) for x in mean], "std": [float(x) for x in std]}


def cmd_mini(push, ckpt=None, tokenizer_dir=None, onnx_struct=False):
    keeper_ref = ckpt or f"{MINI_BOARD}/ckpt/{MINI_ARM}_s{MINI_SEED}.pt"
    ck = resolve_ckpt(keeper_ref, torch.device("cpu"))
    is_struct = ck.get("variant") == "TS" or ck.get("arch") == "struct"

    out = ROOT / "data" / "bundles" / "mini"          # data/ gitignored
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)

    if is_struct:
        old_ids = None
        if tokenizer_dir is not None:
            oids_p = Path(tokenizer_dir) / "old_ids.npy"
            if oids_p.exists():
                old_ids = np.load(oids_p)

        if onnx_struct:
            table_p, struct_p, head_p, emb, head = build_struct(ck, out)
            sizes = " | ".join(f"{p.name} {p.stat().st_size / 1e6:.1f} MB"
                               for p in sorted(out.iterdir()))
            print(f"built {sizes} (struct onnx r{emb.hidden_size})", flush=True)
            for chunk in (CHUNK, 16):
                flips, n, dp = parity_struct(table_p, struct_p, head_p, emb, head, chunk=chunk)
                if flips:
                    raise SystemExit(f"ONNX parity gate FAILED: {flips}/{n} flips at chunk {chunk} -- "
                                     "built graph drifts from torch")
                print(f"gate OK: 0/{n} flips over random inputs, chunk {chunk} (max |dp| {dp:.1e})",
                      flush=True)
        else:
            table_p, head_npz_p, emb, head = build_struct_numpy(ck, out, old_ids=old_ids)
            sizes = " | ".join(f"{p.name} {p.stat().st_size / 1e6:.2f} MB"
                               for p in sorted(out.iterdir()))
            print(f"built {sizes} (struct numpy fp16 r{emb.hidden_size} V={emb.tok.weight.shape[0]:,})",
                  flush=True)
            for chunk in (CHUNK, 16):
                flips, n, dp = parity_struct_numpy(table_p, head_npz_p, emb, head, chunk=chunk)
                if flips:
                    raise SystemExit(f"NumPy parity gate FAILED: {flips}/{n} flips at chunk {chunk} -- "
                                     "built bundle drifts from torch")
                print(f"gate OK: 0/{n} flips over random inputs, chunk {chunk} (max |dp| {dp:.1e})",
                      flush=True)

        _write_tokenizer(ck.get("model", DEFAULT_BACKBONE), out, tokenizer_dir=tokenizer_dir)
        _write_json(out / "manifest.json", {
            "mode": "mini",
            "arch": "struct",
            "feats": ck.get("feats", "ABC"),
            "strip_md": True,
            "window": WINDOW,
            "cap": 0,
            "rank": int(ck.get("rank", emb.hidden_size)),
            "quant": ck.get("quant", "int4_asym"),
            "vocab_size": int(emb.tok.weight.shape[0]),
            "zscore": _zscore_dict(ck["zscore"]),
            "source": _provenance(keeper_ref),
        })
    else:
        assert ck.get("kind") == "table" and not ck.get("int8") and ck.get("feats") == "ABC"
        table_p, head_p, emb, head, d_in = build_mini(ck, out)   # writes the table + split head pair
        sizes = " | ".join(f"{p.name} {p.stat().st_size / 1e6:.1f} MB"
                           for p in sorted(out.iterdir()))
        print(f"built {sizes} (d_in {d_in})", flush=True)

        for chunk in (CHUNK, 16):                     # refuse to ship on drift, across chunk edges too
            flips, n, _ = parity(table_p, head_p, emb, head, d_in, chunk=chunk)
            if flips:
                raise SystemExit(f"ONNX parity gate FAILED: {flips}/{n} flips at chunk {chunk} -- "
                                 "built graph drifts from torch")
            print(f"gate OK: 0/{n} flips over random inputs, chunk {chunk}", flush=True)

        _write_tokenizer(ck["model"], out)
        _write_json(out / "manifest.json", {
            "mode": "mini",
            "feats": ck["feats"],                     # "ABC"
            "window": WINDOW,                         # unused by mini (no windowing); schema
            "cap": 0,
            "zscore": _zscore_dict(ck["zscore"]),
            "source": _provenance(keeper_ref),
        })
    _report(out)
    if push:
        if is_struct:
            rank = int(ck.get("rank", emb.hidden_size))
            quant = ck.get("quant", "int4_asym")
            label = f"struct r{rank} {quant} ({Path(keeper_ref).name})"
        else:
            label = Path(keeper_ref).name if ckpt else None
        _push_bundle(out, "mini", label=label)


def cmd_base(push):
    keeper_ref = f"{BASE_BOARD}/ckpt/{BASE_ARM}_s{BASE_SEED}.pt"
    ck = resolve_ckpt(keeper_ref, torch.device("cpu"))
    assert ck.get("kind") != "table", "base wants an encoder keeper, not a table keeper"

    out = ROOT / "data" / "bundles" / "base"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)

    n = ck["layers"]
    config = AutoConfig.from_pretrained(ck["model"])
    config.num_hidden_layers = n                      # truncate to the trained depth
    if getattr(config, "layer_types", None):          # ModernBERT: one entry per layer --
        config.layer_types = config.layer_types[:n]   # keep in sync or validate() fails
    config.save_pretrained(out)                        # writes config.json

    torch.save({"encoder": ck["encoder"], "head_state": ck["head_state"]}, out / "weights.pt")
    _write_tokenizer(ck["model"], out)
    manifest = {
        "mode": "base",
        "feats": ck.get("feats"),                     # None for the text-only encoder
        "hidden": ck.get("hidden", 256),              # BiGRU head hidden
        "window": WINDOW,
        "cap": ck.get("cap", 0),
        "source": _provenance(keeper_ref),
    }
    if ck.get("zscore") is not None:
        _idx, mean, std = ck["zscore"]
        manifest["zscore"] = {"mean": [float(x) for x in mean], "std": [float(x) for x in std]}
    _write_json(out / "manifest.json", manifest)

    # self-check: the saved config.json must re-read to the trained depth, and the runtime
    # arch must strict-load the keeper's weights (catches a bad bake -- e.g. layer_types drift).
    saved = AutoConfig.from_pretrained(out)
    assert saved.num_hidden_layers == n, f"config.json depth {saved.num_hidden_layers} != {n}"
    if getattr(saved, "layer_types", None):
        assert len(saved.layer_types) == n, "config.json layer_types out of sync with num_hidden_layers"
    enc = build_encoder(ck["model"], n)
    enc.load_state_dict(ck["encoder"])                 # strict: keys must match exactly
    head = build_head("bigru", d_in=enc.config.hidden_size + feature_dim(ck.get("feats")),
                      hidden=ck.get("hidden", 256))
    head.load_state_dict(ck["head_state"])
    print("self-check OK: config re-reads, encoder + head strict-load", flush=True)

    _report(out)
    if push:
        _push_bundle(out, "base")


def _report(out):
    print(f"assembled {out.parent.name}/{out.name} bundle:", flush=True)
    for p in sorted(out.iterdir()):
        print(f"  {p.name:22} {p.stat().st_size / 1e6:8.1f} MB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("artifact", choices=["mini", "base"])
    ap.add_argument("--push", action="store_true", help=f"upload the bundle to {RELEASE_REPO}")
    ap.add_argument("--ckpt", default=None,
                    help="override keeper ref (local path or models-repo relative)")
    ap.add_argument("--tokenizer-dir", default=None,
                    help="directory holding pruned tokenizer.json(.gz) and old_ids.npy")
    ap.add_argument("--onnx", action="store_true",
                    help="build legacy ONNX struct bundle instead of pure-NumPy fp16")
    args = ap.parse_args()
    if args.push:
        load_dotenv(ROOT / ".env")
    if args.artifact == "mini":
        cmd_mini(args.push, ckpt=args.ckpt, tokenizer_dir=args.tokenizer_dir,
                 onnx_struct=args.onnx)
    else:
        cmd_base(args.push)


if __name__ == "__main__":
    main()
