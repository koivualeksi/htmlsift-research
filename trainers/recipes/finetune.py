"""Recipe finetune: fine-tune an encoder+head on one board, select the epoch on val, then
optionally score test (export_test) and post-hoc int8 variants (quant_eval). init starts
encoder+head from an encoder keeper instead of the pretrained backbone and a random head.
"""
import copy

import torch
from htmlsift.core.features import apply_zscore
from transformers import AutoTokenizer

from core.loader import resolve_ckpt
from core.model import build_encoder, build_head, infer_page
from core.quant import emb_int8_fakequant, patch_qat_w8a8, ptq_dynamic
from core.training import feature_dim, zscore_stats
from trainers.loop import train_encoder
from trainers.recipes import bench, cached
from vendors.shared import bench_ops
from vendors.shared.arms import WINDOW, build_arms


def _arm(cfg):
    """cfg -> the arm dict the keeper loader reads back from a ckpt's meta."""
    (arm,) = build_arms([cfg["model"]], str(cfg["layers"]), [cfg["head"]], [cfg["cap"]],
                        cfg["hidden"], [cfg["feats"]])
    if cfg["qat_w8a8"]:
        arm["name"] += "-qat"
        arm["qat"] = True
    return arm


def name(cfg):
    """The keeper name tools/promote.py gives a kept run: <board>/ckpt/<name>_s<seed>.pt."""
    return (_arm(cfg)["name"]
            + (f"-pw{cfg['pos_weight']:g}" if cfg.get("pos_weight") is not None else "")
            + (f"-nb{cfg['smooth_weight']:g}" if cfg.get("smooth_weight", 0.0) else "")
            + (f"-pf{cfg['page_f1']:g}" if cfg.get("page_f1", 0.0) else "")
            + (f"-ema{cfg['ema']:g}" if cfg.get("ema", 0.0) else "")
            + ("-emaw" if cfg.get("ema_warmup") else "")
            + (f"-ga{cfg['grad_accum']}" if cfg.get("grad_accum", 1) != 1 else ""))


def build_model(arm, dev):
    """One arm's fresh encoder+head on dev; dims from the encoder config plus any
    structural feature columns concatenated at the head input. fp32 (build_encoder
    default) -- the §4 reference dtype."""
    encoder = build_encoder(arm["model"], arm["layers"], device=dev)
    head = build_head(arm.get("head", "bigru"),
                      d_in=encoder.config.hidden_size + feature_dim(arm.get("feats")),
                      hidden=arm.get("hidden", 256)).to(dev)
    return encoder, head


def _init(cfg, arm, dev):
    """Resolve and validate an encoder keeper for init."""
    ck = resolve_ckpt(cfg["init"], dev)
    keys = ("model", "layers", "head", "cap", "feats", "hidden")
    if ck.get("kind") is not None or any(ck.get(k) != arm.get(k) for k in keys):
        raise ValueError(f"init {cfg['init']}: needs an encoder keeper of arm "
                         f"{ {k: arm.get(k) for k in keys} }, got { {k: ck.get(k) for k in keys} }")
    if arm.get("feats") and ck.get("zscore") is None:
        raise ValueError(f"init {cfg['init']}: feature keeper carries no zscore stats")
    return ck


def _feats(cfg, b, ids, ck=None):
    """(z-scored features {track_id: [n, F]}, full-layout zscore stats) or (None, None)."""
    g = cfg["feats"]
    if not g:
        return None, None
    if ck is not None:
        return bench_ops.carried_features(b, ck), ck["zscore"]
    if ids is not None:
        raw, _ = b.load_features(g)
        st = zscore_stats([raw[t] for t in ids if t in raw], g)
        return {t: apply_zscore(a, st) for t, a in raw.items()}, bench_ops.feature_stats(
            b.raw_features(), ids, g)
    return b.load_features(g)[1], b.feature_stats(g)


def _pages(ctx, cfg, arm, ck=None):
    """Tokenizer, (train, val, val scorer), z-scored feats and carried zscore stats --
    shared by every run with the same board, holdout, model, cap, feats, train_limit."""
    b = bench(ctx, cfg)

    def build():
        tok = AutoTokenizer.from_pretrained(arm["model"])
        if cfg["train_limit"] is not None:
            ids = (b.train_subset(cfg["train_limit"], equal=True)
                   if cfg.get("train_stratify") == "equal"
                   else b.train_subset(cfg["train_limit"]))
        else:
            ids = None
        fz, zstats = _feats(cfg, b, ids, ck)
        train_p = b.build_pages(tok, "train", WINDOW, arm["cap"], fz, ctx.limit, ids=ids)
        val_p = b.build_pages(tok, "val", WINDOW, arm["cap"], fz, ctx.limit)
        return tok, (train_p, val_p, b.build_val_scorer(val_p, ctx.eval_workers)), fz, zstats

    key = (cfg["board"], cfg["holdout"], cfg["model"], cfg["cap"], cfg["feats"],
           cfg["train_limit"], cfg.get("train_stratify", "val"),
           cfg.get("init") if arm["feats"] else None)
    return cached(ctx, "pages", key, build)


def _test(ctx, b, model, tok, fz, arm, result):
    """Run the trained model on val+test: export the probs, tune the threshold on val,
    score test at 0.5 (headline) and the val-tuned threshold (upside), fold into result."""
    enc, head = model
    infer = lambda page: infer_page(enc, head, page, ctx.dev, ctx.dev.type == "cuda")
    export = lambda fold: b.export_probs(fold, tok, infer, ctx.probs / f"{fold}.jsonl",
                                         WINDOW, arm["cap"], fz, ctx.limit)
    tp, vp = export("test"), export("val")
    grid = [round(0.30 + 0.05 * i, 2) for i in range(9)]           # 0.30..0.70
    vscan = {t: b.score_fold(vp, "val", t)["f1"] for t in grid}
    vthr = max(vscan, key=vscan.get)
    t05, topt = b.score_fold(tp, "test", 0.5), b.score_fold(tp, "test", vthr)
    result.update(test_f1=round(t05["f1"], 6), test_prec=round(t05["prec"], 6),
                  test_rec=round(t05["rec"], 6), test_n=t05["n"],
                  val_thr=vthr, val_f1_opt=round(vscan[vthr], 6),
                  test_f1_opt=round(topt["f1"], 6))
    for name, ss in bench_ops.score_subsets(b, tp, "test", 0.5).items():
        result.update({f"test_{name}_f1": round(ss["f1"], 6), f"test_{name}_n": ss["n"]})
    print(f"test@0.5 {t05['f1']:.4f} | val-opt thr {vthr:.2f} -> test {topt['f1']:.4f}",
          flush=True)


def _quant_eval(ctx, b, model, tok, fz, arm, result, export_test):
    """Post-hoc int8 variants of the trained fp32 model, scored at 0.5: PTQ-dynamic (the
    dead foil, CPU-only int8) and encoder emb-int8 (size lever, ~0 fold). Adds ptq_ /
    emb_int8_ f1 fields (val, + test with export_test) plus emb_int8_dw (max|dw|)."""
    enc, head = model
    cpu = torch.device("cpu")
    enc_ptq = ptq_dynamic(copy.deepcopy(enc).to(cpu))   # dynamic int8 -> CPU only
    head_cpu = copy.deepcopy(head).to(cpu)
    enc_emb = copy.deepcopy(enc)
    result["emb_int8_dw"] = emb_int8_fakequant(enc_emb)    # in place; returns max|dw|
    variants = {"ptq": (enc_ptq, head_cpu, cpu), "emb_int8": (enc_emb, head, ctx.dev)}
    folds = ["val"] + (["test"] if export_test else [])
    for tag, (e, h, d) in variants.items():
        infer = lambda page, e=e, h=h, d=d: infer_page(e, h, page, d, d.type == "cuda")
        for fold in folds:
            pr = b.export_probs(fold, tok, infer, ctx.probs / f"{tag}_{fold}.jsonl",
                                WINDOW, arm["cap"], fz, ctx.limit)
            result[f"{tag}_{fold}_f1"] = round(b.score_fold(pr, fold, 0.5)["f1"], 6)
    print(f"quant-eval val: fp32 {result['best_val']:.4f} | ptq {result['ptq_val_f1']:.4f} "
          f"| emb-int8 {result['emb_int8_val_f1']:.4f}", flush=True)


def run(cfg, ctx):
    arm = _arm(cfg)
    b = bench(ctx, cfg)
    ck = _init(cfg, arm, ctx.dev) if cfg.get("init") is not None else None
    tok, pages, fz, zstats = _pages(ctx, cfg, arm, ck)
    torch.manual_seed(cfg["seed"])            # head init is part of the seed
    enc, head = build_model(arm, ctx.dev)
    if ck is not None:
        enc.load_state_dict(ck["encoder"])
        head.load_state_dict(ck["head_state"])
        del ck
    if cfg["qat_w8a8"]:
        patch_qat_w8a8(enc)
    if cfg.get("freeze_emb"):
        if hasattr(enc, "gradient_checkpointing_enable"):
            enc.gradient_checkpointing_enable()
        for n, p in enc.named_parameters():
            if "embeddings" in n:
                p.requires_grad_(False)
    ckpt = ctx.folder / "ckpt.pt" if cfg["keep"] else None
    hp = {"head_lr": arm["head_lr"]} if "head_lr" in arm else {}
    if cfg.get("enc_lr") is not None:
        hp["enc_lr"] = cfg["enc_lr"]
    if cfg.get("head_lr") is not None:
        hp["head_lr"] = cfg["head_lr"]
    meta = {**arm, "seed": cfg["seed"]}
    if zstats is not None:
        meta["zscore"] = zstats
    s = train_encoder(enc, head, *pages, ctx.dev, seed=cfg["seed"], epochs=cfg["epochs"],
                      out_path=ckpt, meta=meta, steps=cfg.get("steps"),
                      pos_weight=cfg.get("pos_weight"),
                      smooth_weight=cfg.get("smooth_weight", 0.0),
                      page_f1=cfg.get("page_f1", 0.0), ema=cfg.get("ema", 0.0),
                      ema_warmup=cfg.get("ema_warmup", False),
                      grad_accum=cfg.get("grad_accum", 1), **hp)
    result = {"best_val": s["best_val"], "best_epoch": s["best_epoch"]}
    curves = [{"epoch": m["epoch"], "val": m["val"], "block_f1": m["block_f1"], "loss": m["loss"]}
              for m in s["history"]]
    ctx.probs.mkdir(parents=True, exist_ok=True)
    if cfg["export_test"]:
        _test(ctx, b, (enc, head), tok, fz, arm, result)
    if cfg["quant_eval"]:
        _quant_eval(ctx, b, (enc, head), tok, fz, arm, result, cfg["export_test"])
    del enc, head
    if ctx.dev.type == "cuda":
        torch.cuda.empty_cache()
    return result, curves
