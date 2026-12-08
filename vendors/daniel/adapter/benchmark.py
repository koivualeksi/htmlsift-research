"""DAnIEL Benchmark: fits DAnIEL to a trainer / the cross-board infer tool -- pages
from blocks.jsonl + labels.jsonl, val + fold scored by ROUGE-L (per language) against
the <p>-derived gold. Implements vendors.shared.benchmark.Benchmark, modeled on
WCXBBenchmark (external gold, align-to-ref labels).

DAnIEL trains, if ever, leave-one-language-out: `holdout` names the held-out language
and folds resolve relative to it -- train/val = the other four, test = the held-out one
-- so a LOLO run looks to the trainer like any single-train-fold board and the 5-way
rotation is an outer loop of five benchmarks. holdout=None is the eval-only / zero-shot
mode: test = all 1,689, no train. The metric is never reimplemented -- score is eval.py's
ROUGE-L (per-language tokenized); the per-language macro table stays in eval.py, these
methods return the per-record scalar a trainer monitors on (as in WCXB/WMB).
"""
import atexit
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
import random
from pathlib import Path

from core.training import train_page
from vendors.shared import bench_ops
from vendors.daniel.adapter.eval import ISO, LANGS, score
from vendors.shared.html_text import html_to_text
from vendors.shared.labeling import join_selected
from vendors.wmb.adapter.split import domain_of

DATA = Path(__file__).resolve().parents[1] / "data"
FEATS = DATA / "feats.jsonl"
SEED = 20260815
EN_VAL_PAGES = 75

_POOL = None
_POOL_WORKERS = min(6, os.cpu_count() or 1)
_POOL_MIN_ITEMS = 32
_SCORE_CACHE = {}
_SCORE_CACHE_MAX = 100_000


def _score_item(ref, pred, lang):
    return score(ref, pred, lang)


def _pool():
    global _POOL
    if _POOL is None:
        # Lazy so worker spawns on Windows never create nested pools at import time.
        _POOL = ProcessPoolExecutor(max_workers=_POOL_WORKERS)
        atexit.register(_POOL.shutdown, wait=False)
    return _POOL


def _score_key(ref, pred, lang):
    return (
        hashlib.blake2b(ref.encode("utf-8"), digest_size=16).digest(),
        hashlib.blake2b(pred.encode("utf-8"), digest_size=16).digest(),
        lang,
    )


def _score_many(items):
    # Pure ROUGE-L memoised by content hash so score_subsets, fp32/int8, and multi-seed
    # runs do not rescore identical predictions.
    keys = [_score_key(ref, pred, lang) for ref, pred, lang in items]
    miss_keys = []
    miss_items = []
    seen = set()
    for k, item in zip(keys, items):
        if k not in _SCORE_CACHE and k not in seen:
            seen.add(k)
            miss_keys.append(k)
            miss_items.append(item)
    if miss_items:
        if len(miss_items) < _POOL_MIN_ITEMS or _POOL_WORKERS <= 1:
            scored = [score(ref, pred, lang) for ref, pred, lang in miss_items]
        else:
            refs, preds, langs = zip(*miss_items)
            chunk = max(1, min(16, len(miss_items) // (_POOL_WORKERS * 4)))
            scored = list(_pool().map(_score_item, refs, preds, langs, chunksize=chunk))
        if len(_SCORE_CACHE) + len(scored) > _SCORE_CACHE_MAX:
            _SCORE_CACHE.clear()
        for k, s in zip(miss_keys, scored):
            _SCORE_CACHE[k] = s
    return [_SCORE_CACHE[k] for k in keys]


class DanielBenchmark:
    supports_train_limit = False
    holdout_groups = tuple(LANGS)     # the five languages -- the LOLO holdout set (finetune --lolo)

    def __init__(self, holdout=None):
        assert holdout is None or holdout in LANGS, f"unknown holdout {holdout!r}"
        self.holdout = holdout
        self.name = f"daniel-{ISO[holdout]}" if holdout else "daniel"
        self._all = None          # {tid: (blocks, labels, ref, language)}, joined once
        self._folds = {}          # fold -> that subset, cached
        self._feats = None        # raw feats.jsonl {tid: [n, K]}, loaded once

    # ---- fold resolution (LOLO by language; holdout=None -> all 1,689, eval-only) ----

    def _fold_langs(self, fold):
        if self.holdout is None:
            assert fold == "test", "holdout=None is eval-only: fold must be 'test' (all 1,689)"
            return set(LANGS)
        if fold == "test":
            return {self.holdout}
        # train / val: the four non-holdout languages. val == train (no carve) --
        # the LOLO val-carve is a parked training decision.
        return set(LANGS) - {self.holdout}

    def _all_rows(self):
        if self._all is None:
            meta = {}
            with open(DATA / "daniel.jsonl", encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    meta[r["track_id"]] = (r["reference"], r["language"])
            labels = {}
            with open(DATA / "labels.jsonl", encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    labels[r["track_id"]] = r["labels"]
            rows = {}
            with open(DATA / "blocks.jsonl", encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    tid = r["track_id"]
                    ref, lang = meta[tid]
                    rows[tid] = (r["blocks"], labels[tid], ref, lang)
            self._all = rows
        return self._all

    def _fold_rows(self, fold):
        if fold not in self._folds:
            langs = self._fold_langs(fold)
            self._folds[fold] = {t: v for t, v in self._all_rows().items() if v[3] in langs}
        return self._folds[fold]

    # ---- Benchmark protocol ----

    def build_pages(self, tok, fold, window, cap=0, feats=None, limit=None, ids=None):
        rows = self._fold_rows(fold)
        items = [(tid, blk, lab) for tid, (blk, lab, _, _) in rows.items()
                 if blk and (ids is None or tid in ids)]
        return [train_page(tok, tid, blk, lab, window, cap=cap,
                           feats=(feats[tid] if feats else None))
                for tid, blk, lab in items[:limit]]

    def _fold_blocks(self, fold):
        return {tid: r[0] for tid, r in self._fold_rows(fold).items()}

    def export_probs(self, fold, tok, infer_fn, out_path, window, cap=0, feats=None, limit=None):
        return bench_ops.export_probs(self._fold_blocks, fold, tok, infer_fn, out_path,
                                      window, cap, feats, limit)

    def build_val_scorer(self, val_pages, workers=1):
        """Mean per-record ROUGE-L F1 on the val pages.
        Caches each page's blocks + ref + language once; score_val assembles selected
        blocks (prob > 0.5) via labeling.join_selected and scores through eval.py's
        ROUGE-L -- the one prediction assembly, shared with eval.py / labels.py."""
        rows = self._fold_rows("val")
        blocks = {p["tid"]: rows[p["tid"]][0] for p in val_pages}
        refs = {p["tid"]: rows[p["tid"]][2] for p in val_pages}
        langs = {p["tid"]: rows[p["tid"]][3] for p in val_pages}

        def score_val(pages, probs):
            items = [(refs[p["tid"]],
                      join_selected(blocks[p["tid"]], [v > 0.5 for v in pr]),
                      langs[p["tid"]])
                     for p, pr in zip(pages, probs)]
            f1 = [s["f1"] for s in _score_many(items)]
            return sum(f1) / len(f1)

        return score_val

    def score_fold(self, probs, fold, thr):
        """{n, prec, rec, f1} over the fold at threshold thr, via eval.py's ROUGE-L.
        Prediction = adapt(unescape(block)) for blocks with prob > thr, joined by newline
        -- exactly oracle_preds. Per-record mean (as WCXB/WMB); the per-language macro is
        eval.py's."""
        rows = self._fold_rows(fold)
        items = []
        for tid, pr in probs.items():
            blk, _, ref, lang = rows[tid]
            assert len(pr) == len(blk), f"probs/blocks mismatch {tid}: {len(pr)} vs {len(blk)}"
            items.append((ref, join_selected(blk, [v > thr for v in pr]), lang))
        fs = _score_many(items)
        n = len(fs)
        return {"n": n, "prec": sum(s["prec"] for s in fs) / n,
                "rec": sum(s["rec"] for s in fs) / n, "f1": sum(s["f1"] for s in fs) / n}

    def score_text(self, outputs, fold):
        """{tid: (text, kind)} -> {n, prec, rec, f1}: an extractor's standard output judged
        by DAnIEL ROUGE-L. html-kind flattened to text (html_to_text), text-kind used as-is
        -- the same conversion for every extractor. Overall per-record mean (micro), not the
        per-language macro; the vendored eval.score is the metric. score(ref, pred, lang)."""
        rows = self._fold_rows(fold)
        items = []
        for tid, (text, kind) in outputs.items():
            _, _, ref, lang = rows[tid]
            pred = html_to_text(text) if kind == "html" else text
            items.append((ref, pred, lang))
        fs = _score_many(items)
        n = len(fs)
        return {"n": n, "prec": sum(s["prec"] for s in fs) / n,
                "rec": sum(s["rec"] for s in fs) / n, "f1": sum(s["f1"] for s in fs) / n}

    def score_by_language(self, probs, fold, thr):
        """Per-language ROUGE-L F1 (+ macro over present languages) -- the DAnIEL breakdown
        the Chinese claim needs; score_fold gives only the micro scalar. The ROUGE-L metric
        is eval.score (never reimplemented); this only groups by language, so a partial fold
        (a --limit run) scores the languages it has. Not in the Benchmark Protocol -- the
        driver taps it via hasattr for DAnIEL alone."""
        rows = self._fold_rows(fold)
        langs = []
        items = []
        for tid, pr in probs.items():
            blk, _, ref, lang = rows[tid]
            langs.append(lang)
            items.append((ref, join_selected(blk, [v > thr for v in pr]), lang))
        by = {}
        for lang, s in zip(langs, _score_many(items)):
            by.setdefault(lang, []).append(s["f1"])
        per = {ISO[l]: sum(v) / len(v) for l, v in by.items()}
        return {"macro": sum(per.values()) / len(per), **per}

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


def _daniel_domain(tid):
    """DAnIEL track_ids have the form YYYYMMDD_<host>_<sha256>."""
    parts = tid.split("_")
    assert len(parts) >= 3, f"unexpected DAnIEL track_id {tid!r}"
    return domain_of("http://" + "_".join(parts[1:-1]))


class DanielEnBenchmark(DanielBenchmark):
    """Cross-lingual policy-transfer board: train and val are a domain-grouped carve of
    English (400 train / 75 val), and test is all 1,214 non-English pages (el, pl, ru, zh).
    Implements train_subset (nested prefixes) and per-language test subsets so every run
    records test_{el,pl,ru,zh}_f1 alongside the 4-language micro score.
    """
    supports_train_limit = True
    holdout_groups = ()

    def __init__(self):
        super().__init__(holdout=None)
        self.name = "daniel-en"
        self._carve = None

    def _carved(self):
        if self._carve is None:
            en_ids = sorted(tid for tid, v in self._all_rows().items() if v[3] == "English")
            by_dom = {}
            for tid in en_ids:
                by_dom.setdefault(_daniel_domain(tid), []).append(tid)
            doms = sorted(by_dom)
            random.Random(SEED).shuffle(doms)
            val = set()
            for d in doms:
                if len(val) >= EN_VAL_PAGES:
                    break
                val.update(by_dom[d])
            self._carve = {"train": set(en_ids) - val, "val": val}
        return self._carve

    def _fold_rows(self, fold):
        if fold not in self._folds:
            if fold == "test":
                self._folds[fold] = {t: v for t, v in self._all_rows().items() if v[3] != "English"}
            elif fold in ("train", "val"):
                ids = self._carved()[fold]
                self._folds[fold] = {t: v for t, v in self._all_rows().items() if t in ids}
            else:
                raise ValueError(f"unknown fold {fold!r}")
        return self._folds[fold]

    def train_subset(self, n, seed=SEED):
        """Nested prefix of n non-empty English training pages."""
        pool = sorted(tid for tid, (blk, _, _, _) in self._fold_rows("train").items() if blk)
        random.Random(seed).shuffle(pool)
        return set(pool[:n])

    def subsets(self, fold):
        if fold != "test":
            return {}
        by = {}
        for tid, (_, _, _, lang) in self._fold_rows("test").items():
            by.setdefault(ISO[lang], set()).add(tid)
        return by
