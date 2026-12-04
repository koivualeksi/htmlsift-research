"""Recipe table: the no-encoder model -- pool the backbone's frozen token-embedding table
per block and train a head on it, no transformer layers, no window. emb fp32 or int8
(fake-quantised table). keep saves the head + config + this board's z-score stats as
ckpt.pt; export_test reloads it through the keeper loader and scores val + test.

extra: neutral-distill adds teacher pseudo-labeled pages (vendors.neutral.adapter.distill)
to the train fold only, repeated extra_repeat times (0 is the same run without them).

init: start the head from a full-width table keeper instead of a random init, and use the
z-score it carries (never refit), so its features mean what they meant when it trained.
"""
import atexit
import tempfile

import numpy as np
import torch
from transformers import AutoTokenizer

from htmlsift.core.features import apply_zscore
from htmlsift.extractor import THRESHOLD
from core.loader import build_infer, resolve_ckpt
from core.model import build_head, build_table_embedder, pool_table_pages_memmap
from core.training import zscore_stats
from trainers.loop import train_head
from trainers.objective import Objective
from trainers.recipes import bench, cached
from vendors.shared import bench_ops
from vendors.shared.arms import MODELS, WINDOW


def name(cfg):
    """The keeper name tools/promote.py gives a kept run: <board>/ckpt/<name>_s<seed>.pt.
    The shipped mini is 311m-table-bigru-fABC."""
    return (f"{cfg['model']}-table" + ("-int8" if cfg["emb"] == "int8" else "")
            + (f"-h{cfg['hidden']}" if cfg["hidden"] != 256 else "")
            + (f"+{cfg['extra']}{cfg['extra_repeat']}" if cfg["extra"] else "")
            + (f"-ew{cfg['extra_weight']:g}" if cfg.get("extra_weight", 1.0) != 1.0 else "")
            + f"-{cfg['head']}-f{cfg['feats'] or 'none'}"
            + (f"-len{cfg['len_cap']}f{cfg['len_floor']:g}"
               + ("" if cfg.get("len_side", "both") == "both" else cfg["len_side"])
               if cfg.get("len_cap") is not None else "")
            + ("-pn" if cfg.get("page_norm") else "")
            + (f"-pw{cfg['pos_weight']:g}" if cfg.get("pos_weight") is not None else "")
            + (f"-fp{cfg['fp_weight']:g}" if cfg.get("fp_weight", 1.0) != 1.0 else "")
            + (f"-box{cfg['fp_box']}" if cfg.get("fp_box") is not None else "")
            + (f"-fg{cfg['focal_gamma']:g}" if cfg.get("focal_gamma", 0) else "")
            + (f"-ls{cfg['label_smooth']:g}" if cfg.get("label_smooth", 0.0) else "")
            + (f"-nb{cfg['smooth_weight']:g}" if cfg.get("smooth_weight", 0.0) else "")
            + (f"-bm{cfg['box_mass']:g}" if cfg.get("box_mass", 0.0) else "")
            + (f"-pf{cfg['page_f1']:g}" if cfg.get("page_f1", 0.0) else "")
            + (f"-ema{cfg['ema']:g}" if cfg.get("ema", 0.0) else "")
            + ("-emaw" if cfg.get("ema_warmup") else "")
            + (f"-{cfg['lr_schedule']}" if cfg.get("lr_schedule", "const") != "const" else "")
            + (f"-bo{cfg['batch_order']}" if cfg.get("batch_order", "len") != "len" else "")
            + (f"-td{cfg['text_drop']:g}" if cfg.get("text_drop", 0.0) else "")
            + (f"-fd{cfg['feat_drop']:g}" if cfg.get("feat_drop", 0.0) else "")
            + ("-plain" if cfg.get("plain") else ""))


def _extra_src(cfg):
    if cfg["extra"] == "neutral-distill":
        from vendors.neutral.adapter import distill
        return distill
    return None


def _pages(ctx, cfg):
    """Tokenizer, train/val pages, val scorer and the extra pages, per board x model."""
    def build():
        b = bench(ctx, cfg)
        tok = AutoTokenizer.from_pretrained(MODELS[cfg["model"]][0])
        train_p = b.build_pages(tok, "train", WINDOW, limit=ctx.limit)
        val_p = b.build_pages(tok, "val", WINDOW, limit=ctx.limit)
        src = _extra_src(cfg)
        ext_p = src.build_pages(tok, WINDOW, ctx.limit) if src else []
        clash = {p["tid"] for p in ext_p} & {p["tid"] for p in train_p + val_p}
        if clash:
            raise RuntimeError(f"{len(clash)} extra track_ids collide with {b.name}")
        return train_p, val_p, b.build_val_scorer(val_p, ctx.eval_workers), ext_p

    return cached(ctx, "pages", (cfg["board"], cfg["model"], cfg["extra"], cfg.get("plain")), build)


def _pooled(ctx, cfg, train_p, val_p, ext_p):
    """Per-page pooled table embeddings (train, val, extra) for one model x emb, backed
    by temp memmaps so large distillation corpora stay within 12 GiB host RAM."""
    def build():
        embedder = build_table_embedder(MODELS[cfg["model"]][0], int8=(cfg["emb"] == "int8"),
                                        device=ctx.dev)
        tmp = tempfile.TemporaryDirectory(prefix="htmlsift_pool_")
        atexit.register(tmp.cleanup)
        out = tuple(
            pool_table_pages_memmap(embedder, p, ctx.dev, f"{tmp.name}/{tag}.f32") if p else []
            for tag, p in (("train", train_p), ("val", val_p), ("ext", ext_p))
        )
        del embedder
        if ctx.dev.type == "cuda":
            torch.cuda.empty_cache()
        return (*out, tmp)

    key = (cfg["board"], cfg["model"], cfg["extra"], cfg["emb"], cfg.get("plain"))
    return cached(ctx, "pooled", key, build)[:3]


def _init(cfg):
    """The keeper an init run starts from, refused unless its head fits this config."""
    ck = resolve_ckpt(cfg["init"], torch.device("cpu"))
    want = {"kind": "table", "model": MODELS[cfg["model"]][0], "int8": cfg["emb"] == "int8",
            "head": cfg["head"], "feats": cfg["feats"], "hidden": cfg["hidden"]}
    got = {k: ck.get(k) for k in want}
    if got != want or "proj" in ck:
        raise ValueError(f"init {cfg['init']}: needs a full-width keeper {want}, got {got}"
                         + (" (low-rank)" if "proj" in ck else ""))
    return ck


def _feats(ctx, cfg, b, train_p_s):
    """(z-scored features {track_id: [n, F]}, the full-layout stats the ckpt carries),
    or (None, None) for text-only. A train_limit refits the z-score on those N pages, and
    the ckpt carries that refit, so it is scored as it trained; extra pages use the host
    board's stats, never refit."""
    g = cfg["feats"]
    if not g:
        return None, None
    if cfg.get("init") is not None:
        ck = _init(cfg)
        return bench_ops.carried_features(b, ck), ck["zscore"]
    raw, z = cached(ctx, "feats", (cfg["board"], cfg.get("holdout"), g),
                    lambda: b.load_features(g))
    if cfg["train_limit"] is not None:
        sub = {p["tid"] for p in train_p_s}
        st = zscore_stats([raw[t] for t in sub if t in raw], g)
        z = {t: apply_zscore(a, st) for t, a in raw.items()}
        carried = bench_ops.feature_stats(b.raw_features(), sub, g)
    else:
        carried = b.feature_stats(g)
    src = _extra_src(cfg)
    if src:
        xr, xz = src.load_features(b.feature_stats(g), g)
        z = {**z, **xz}
    return z, carried


def _save(ctx, cfg, head, zstats):
    ck = ctx.folder / "ckpt.pt"
    torch.save({"kind": "table", "model": MODELS[cfg["model"]][0], "int8": cfg["emb"] == "int8",
                "head": cfg["head"], "feats": cfg["feats"], "hidden": cfg["hidden"],
                "head_state": head.state_dict(),
                "zscore": zstats}, ck)
    print(f"  saved {ck}", flush=True)
    return ck


def _export_test(ctx, b, ck_path, result):
    """Reload the saved ckpt through the keeper loader -- the path bench/accuracy/predict.py
    --ckpt scores -- and fold val + test F1 at the threshold into result. An fp32-table run
    is also scored with its table int8 at inference (predict's --table-int8, the shipped mini)."""
    ck = torch.load(ck_path, map_location=ctx.dev, weights_only=False)
    feats = bench_ops.carried_features(b, ck)
    variants = [("", ck["int8"])] + ([("_int8", True)] if not ck["int8"] else [])
    for sfx, int8 in variants:
        tok, infer, _kind, cap = build_infer({**ck, "int8": int8}, ctx.dev)
        for fold in ("val", "test"):        # val probs ship with the run (errors.py); test stays on the pod
            out = (ctx.folder if fold == "val" else ctx.probs) / f"{fold}{sfx}.jsonl"
            pr = b.export_probs(fold, tok, infer, out, WINDOW, cap, feats, ctx.limit)
            s = b.score_fold(pr, fold, THRESHOLD)
            result.update({f"{fold}{sfx}_f1": round(s["f1"], 6), f"{fold}{sfx}_n": s["n"]})
            for name, ss in bench_ops.score_subsets(b, pr, fold, THRESHOLD).items():
                result.update({f"{fold}_{name}{sfx}_f1": round(ss["f1"], 6),
                               f"{fold}_{name}{sfx}_n": ss["n"]})
        print(f"  ckpt{sfx}: val {result[f'val{sfx}_f1']:.4f} "
              f"test {result[f'test{sfx}_f1']:.4f} (n={result[f'test{sfx}_n']})", flush=True)


class _CatSeq:
    """Lazy [emb | feats] view per page so train_head packs batches without duplicating
    all pooled embeddings in RAM."""

    def __init__(self, pages, emb, z):
        self.pages = pages
        self.emb = emb
        self.z = z
        self.lengths = [len(p["chars"]) for p in pages]

    def __len__(self):
        return len(self.pages)

    def __getitem__(self, i):
        e = self.emb[i]
        return np.concatenate([e, self.z[self.pages[i]["tid"]]], 1) if self.z is not None else e


def run(cfg, ctx):
    b = bench(ctx, cfg)
    train_p, val_p, score_val, ext_p = _pages(ctx, cfg)
    etr, eva, eext = _pooled(ctx, cfg, train_p, val_p, ext_p)
    idx = list(range(len(train_p)))
    if cfg["train_limit"] is not None:
        keep = b.train_subset(cfg["train_limit"])
        idx = [i for i, p in enumerate(train_p) if p["tid"] in keep]
    n = cfg["extra_repeat"] or 0
    tp = [train_p[i] for i in idx] + ext_p * n
    et = [etr[i] for i in idx] + eext * n
    yt = [train_p[i]["y"] for i in idx] + [p["y"] for p in ext_p] * n
    z, zstats = _feats(ctx, cfg, b, [train_p[i] for i in idx])
    print(f"[table {cfg['model']} {cfg['emb']} {cfg['head']} {cfg['feats'] or 'none'} "
          f"s{cfg['seed']}: {len(tp)} train pages]", flush=True)

    tx, vx = _CatSeq(tp, et, z), _CatSeq(val_p, eva, z)
    torch.manual_seed(cfg["seed"])            # head init is part of the seed
    head = build_head(cfg["head"], d_in=tx[0].shape[1], hidden=cfg["hidden"]).to(ctx.dev)
    if cfg.get("init") is not None:
        head.load_state_dict(_init(cfg)["head_state"])
    ew = cfg.get("extra_weight", 1.0)
    pw = ([1.0] * len(idx) + [float(ew)] * (len(tp) - len(idx))) if ew != 1.0 else None
    s = train_head(head, tx, yt, vx, val_p, score_val, ctx.dev,
                   Objective(cfg, yt, [p["chars"] for p in tp], ctx.dev,
                             [p["box"] for p in tp], page_weights=pw),
                   epochs=cfg["epochs"], seed=cfg["seed"], batch_size=cfg["batch_size"],
                   head_lr=cfg["head_lr"], ema=cfg.get("ema", 0.0),
                   ema_warmup=cfg.get("ema_warmup", False),
                   lr_schedule=cfg.get("lr_schedule", "const"),
                   batch_order=cfg.get("batch_order", "len"), steps=cfg.get("steps"))
    result = {"best_val": s["best_val"], "best_epoch": s["best_epoch"]}
    if cfg["extra"]:
        result["extra_pages"] = len(ext_p)
    curves = s["history"]
    if cfg["keep"]:
        ck = _save(ctx, cfg, head, zstats)
        if cfg["export_test"]:
            ctx.probs.mkdir(parents=True, exist_ok=True)
            _export_test(ctx, b, ck, result)
    return result, curves
