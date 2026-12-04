"""Neutral Benchmark: fits the 2,035-page neutral corpus to a trainer and local
inspection tools. Implements vendors.shared.benchmark.Benchmark.

Folds come strictly from seed_fold:train|val|test in each record's reasons (1,488 / 275 / 272).
Scoring is mean per-page char-weighted F1 at threshold 0.5 (uniform across spaced and
unspaced scripts such as CJK/Thai), alongside block F1. subsets("test") exposes all 6
page types and en vs non_en so finetune/table runs record per-slice test F1 in run.yaml.

CLI inspection (after pulling a run's ckpt.pt or probs jsonl):
    python vendors/neutral/adapter/benchmark.py --probs test.jsonl
    python vendors/neutral/adapter/benchmark.py --ckpt runs/<id>/ckpt.pt --device cpu
"""
import argparse
import json
from pathlib import Path

from htmlsift.extractor import THRESHOLD

from core.training import train_page
from vendors.shared import bench_ops

DATA = Path(__file__).resolve().parents[1] / "data"
BLOCKS = DATA / "blocks.jsonl"
FEATS = DATA / "feats.jsonl"
FOLDS = ("train", "val", "test")
PAGE_TYPES = ("article", "listing", "product", "service", "thread", "other")


def _weighted_prf(weights, labels, pred):
    """Weighted (prec, rec, f1) over parallel sequences; empty gold scores 1 iff nothing
    is selected (matching wcxb_eval.word_f1 and labeling.PageScore)."""
    tp = sel = gold = 0
    for w, y, p in zip(weights, labels, pred, strict=True):
        if y:
            gold += w
            if p:
                tp += w
        if p:
            sel += w
    if gold == 0:
        return (1.0, 1.0, 1.0) if sel == 0 else (0.0, 0.0, 0.0)
    if sel == 0:
        return (0.0, 0.0, 0.0)
    prec, rec = tp / sel, tp / gold
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def char_f1(blocks, labels, pred):
    """Per-page char-weighted (prec, rec, f1) over rendered blocks."""
    return _weighted_prf((len(b) for b in blocks), labels, pred)


def block_f1(labels, pred):
    """Per-page unweighted block (prec, rec, f1)."""
    return _weighted_prf((1 for _ in labels), labels, pred)


class NeutralBenchmark:
    name = "neutral"
    holdout_groups = ()
    supports_train_limit = False

    def __init__(self):
        self._all = None
        self._folds = {}
        self._feats = None

    def _all_rows(self):
        if self._all is None:
            rows = {}
            with open(BLOCKS, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    rows[r["track_id"]] = r
            self._all = rows
        return self._all

    def _fold_rows(self, fold):
        if fold not in FOLDS:
            raise ValueError(f"unknown fold {fold!r}; expected one of {FOLDS}")
        if fold not in self._folds:
            self._folds[fold] = {t: r for t, r in self._all_rows().items() if r["fold"] == fold}
        return self._folds[fold]

    def subsets(self, fold):
        """Named test subsets scored beside the whole fold (bench_ops.score_subsets)."""
        if fold != "test":
            return {}
        rows = self._fold_rows(fold)
        out = {pt: {t for t, r in rows.items() if r["page_type"] == pt} for pt in PAGE_TYPES}
        out["en"] = {t for t, r in rows.items() if r["lang"] == "en"}
        out["non_en"] = {t for t, r in rows.items() if r["lang"] != "en"}
        return out

    # ---- Benchmark protocol ----

    def build_pages(self, tok, fold, window, cap=0, feats=None, limit=None, ids=None):
        rows = self._fold_rows(fold)
        items = [(tid, r["blocks"], r["labels"]) for tid, r in rows.items()
                 if r["blocks"] and (ids is None or tid in ids)]
        return [train_page(tok, tid, blk, lab, window, cap=cap,
                           feats=(feats[tid] if feats else None))
                for tid, blk, lab in items[:limit]]

    def _fold_blocks(self, fold):
        return {tid: r["blocks"] for tid, r in self._fold_rows(fold).items()}

    def export_probs(self, fold, tok, infer_fn, out_path, window, cap=0, feats=None, limit=None):
        return bench_ops.export_probs(self._fold_blocks, fold, tok, infer_fn, out_path,
                                      window, cap, feats, limit)

    def build_val_scorer(self, val_pages, workers=1):
        """Mean per-page char-weighted F1 at THRESHOLD (0.5) over val_pages."""
        rows = self._fold_rows("val")
        cached = {p["tid"]: (rows[p["tid"]]["blocks"], rows[p["tid"]]["labels"])
                  for p in val_pages}

        def score_val(pages, probs):
            fs = [char_f1(*cached[p["tid"]], [v > THRESHOLD for v in pr])[2]
                  for p, pr in zip(pages, probs, strict=True)]
            return sum(fs) / len(fs)

        return score_val

    def score_fold(self, probs, fold, thr):
        """{n, prec, rec, f1, block_f1, page_block_f1} over the fold at threshold thr.
        prec/rec/f1 are mean per-page char-weighted; block_f1 is micro across all blocks
        (matching trainers/loop.py), page_block_f1 is mean per-page block F1."""
        rows = self._fold_rows(fold)
        char_scores, blk_scores = [], []
        tp = fp = fn = 0
        for tid, pr in probs.items():
            r = rows[tid]
            blk, lab = r["blocks"], r["labels"]
            assert len(pr) == len(blk), f"probs/blocks mismatch {tid}: {len(pr)} vs {len(blk)}"
            pred = [v > thr for v in pr]
            char_scores.append(char_f1(blk, lab, pred))
            blk_scores.append(block_f1(lab, pred)[2])
            for y, p in zip(lab, pred, strict=True):
                if p and y:
                    tp += 1
                elif p and not y:
                    fp += 1
                elif y and not p:
                    fn += 1
        n = len(char_scores)
        bp = tp / max(tp + fp, 1)
        br = tp / max(tp + fn, 1)
        bf1 = 2 * bp * br / max(bp + br, 1e-9)
        return {
            "n": n,
            "prec": sum(p for p, _, _ in char_scores) / n,
            "rec": sum(r for _, r, _ in char_scores) / n,
            "f1": sum(f for _, _, f in char_scores) / n,
            "block_f1": bf1,
            "page_block_f1": sum(blk_scores) / n,
        }

    def score_text(self, outputs, fold):
        raise NotImplementedError(
            "neutral is a block-labeled board; score block probs with score_fold"
        )

    def raw_features(self):
        if self._feats is None:
            self._feats = bench_ops.raw_features(FEATS)
        return self._feats

    def _train_ids(self):
        return self._fold_rows("train").keys()

    def load_features(self, group="ABC"):
        return bench_ops.load_features(self.raw_features(), self._train_ids(), group)

    def feature_stats(self, group="ABC"):
        return bench_ops.feature_stats(self.raw_features(), self._train_ids(), group)


def _report(bench, probs, fold, thr, worst_n):
    rows = bench._fold_rows(fold)
    overall = bench.score_fold(probs, fold, thr)
    print(f"\nneutral/{fold} @ thr={thr:.2f} (n={overall['n']})")
    print(f"  char  P={overall['prec']:.4f}  R={overall['rec']:.4f}  F1={overall['f1']:.4f}")
    print(f"  block micro-F1={overall['block_f1']:.4f}  page-F1={overall['page_block_f1']:.4f}")

    def show_group(title, buckets):
        print(f"\n{title}")
        print(f"  {'slice':<18} {'n':>3}  {'char_P':>6} {'char_R':>6} {'char_F1':>7}  {'blk_F1':>6}")
        for name, ids in buckets:
            sub = {t: probs[t] for t in ids if t in probs}
            if not sub:
                continue
            s = bench.score_fold(sub, fold, thr)
            print(f"  {name:<18} {s['n']:>3}  {s['prec']:>6.4f} {s['rec']:>6.4f} "
                  f"{s['f1']:>7.4f}  {s['block_f1']:>6.4f}")

    show_group("Per page_type",
               [(pt, [t for t, r in rows.items() if r["page_type"] == pt]) for pt in PAGE_TYPES])
    show_group("EN vs non-EN", [
        ("en", [t for t, r in rows.items() if r["lang"] == "en"]),
        ("non_en", [t for t, r in rows.items() if r["lang"] != "en"]),
    ])
    groups = sorted({r["group"] for r in rows.values()})
    show_group("Per script group",
               [(g, [t for t, r in rows.items() if r["group"] == g]) for g in groups])

    per_page = []
    for tid, pr in probs.items():
        r = rows[tid]
        pred = [v > thr for v in pr]
        cp, cr, cf = char_f1(r["blocks"], r["labels"], pred)
        bf = block_f1(r["labels"], pred)[2]
        gold_ch = sum(len(b) for b, y in zip(r["blocks"], r["labels"], strict=True) if y)
        per_page.append((cf, cp, cr, bf, tid, r["page_type"], r["lang"], r["group"],
                         len(r["blocks"]), gold_ch, r.get("url", "")))
    per_page.sort(key=lambda x: x[0])
    print(f"\nWorst {min(worst_n, len(per_page))} pages (by char_F1)")
    print(f"  {'id':<16} {'type':<8} {'lang':<4} {'group':<14} {'blk':>4} {'g_ch':>6}  "
          f"{'cP':>5} {'cR':>5} {'cF1':>5} {'bF1':>5}  url")
    for cf, cp, cr, bf, tid, pt, lng, grp, nb, gch, url in per_page[:worst_n]:
        print(f"  {tid:<16} {pt:<8} {lng:<4} {grp:<14} {nb:>4} {gch:>6}  "
              f"{cp:>5.3f} {cr:>5.3f} {cf:>5.3f} {bf:>5.3f}  {url}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--probs", help="{track_id, probs} jsonl")
    grp.add_argument("--ckpt", help="ckpt path or repo-relative keeper ref")
    ap.add_argument("--fold", choices=FOLDS, default="test")
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--worst", type=int, default=15)
    args = ap.parse_args(argv)

    bench = NeutralBenchmark()
    if args.probs:
        with open(args.probs, encoding="utf-8") as f:
            probs = {r["track_id"]: r["probs"] for r in map(json.loads, f)}
    else:
        import tempfile

        import torch

        from core.loader import build_infer, resolve_ckpt
        from vendors.shared.arms import WINDOW

        dev = torch.device(args.device)
        ck = resolve_ckpt(args.ckpt, dev)
        feats = bench_ops.carried_features(bench, ck)
        tok, infer_fn, _kind, cap = build_infer(ck, dev)
        with tempfile.TemporaryDirectory() as tmp:
            probs = bench.export_probs(args.fold, tok, infer_fn, Path(tmp) / "probs.jsonl",
                                       WINDOW, cap, feats)
    _report(bench, probs, args.fold, args.threshold, args.worst)


if __name__ == "__main__":
    main()
