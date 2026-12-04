"""Unit: vendors/neutral render-match gate, char-weighted/block F1 scoring, fold splits,
and test subsets. Synthetic data only, no private corpus needed."""
import hashlib
import json

import pytest

from vendors.neutral.adapter import benchmark as nb
from vendors.neutral.adapter.blocks import LIBXML2, check_record, render_page
from vendors.shared import bench_ops
from vendors.shared.benchmark import load_benchmark

HTML = ("<html><body><nav><a href='/'>Home</a> <a href='/a'>About</a></nav>"
        "<article><h1>Title</h1><p>First paragraph.</p><p>Second paragraph.</p></article>"
        "<footer>Copyright</footer></body></html>")


def record(html=HTML, **over):
    blocks = render_page(html)
    rec = {
        "id": "0123456789abcdef",
        "url": "https://example.com/a",
        "html_sha256": hashlib.sha256(html.encode("utf-8")).hexdigest(),
        "render": {"libxml2": LIBXML2},
        "reasons": ["neutral_seed:test", "seed_fold:train", "group:en", "lang:en"],
        "page_type": "article",
        "blocks": blocks,
        "labels": [0] * len(blocks),
    }
    return {**rec, **over}


def test_check_record_match_kept():
    rec = record()
    blocks, labels, fa, meta = check_record(rec, HTML, feats="ABC")
    assert blocks == rec["blocks"] and labels == rec["labels"]
    assert fa.shape[0] == len(blocks) > 2
    assert meta == {"fold": "train", "page_type": "article", "group": "en",
                    "lang": "en", "url": "https://example.com/a"}


@pytest.mark.parametrize("edit", [
    lambda b: [b[0] + " x"] + b[1:],
    lambda b: b[:-1],
    lambda b: b + ["extra"],
    lambda b: [b[0].rstrip() + " "] + b[1:],
])
def test_check_record_drift_dropped(edit):
    rec = record()
    blocks = edit(rec["blocks"])
    assert check_record({**rec, "blocks": blocks, "labels": [0] * len(blocks)}, HTML) is None


def test_check_record_malformed_raises():
    with pytest.raises(ValueError, match="html_sha256"):
        check_record(record(), HTML.replace("Title", "Other"))
    with pytest.raises(ValueError, match="libxml2"):
        check_record(record(render={"libxml2": "0.0.0"}), HTML)
    rec = record()
    with pytest.raises(ValueError, match="parallel"):
        check_record({**rec, "labels": rec["labels"][:-1]}, HTML)
    with pytest.raises(ValueError, match="parallel"):
        check_record({**rec, "labels": [2] + rec["labels"][1:]}, HTML)
    with pytest.raises(ValueError, match="seed_fold"):
        check_record(record(reasons=["group:en", "lang:en"]), HTML)
    with pytest.raises(ValueError, match="unknown seed_fold"):
        check_record(record(reasons=["seed_fold:dev", "group:en", "lang:en"]), HTML)


def test_char_and_block_f1():
    # Block 0 has 10 chars (gold=1, pred=1); block 1 has 2 chars (gold=0, pred=1)
    blocks = ["a" * 10, "bb"]
    labels = [1, 0]
    pred = [True, True]
    cp, cr, cf = nb.char_f1(blocks, labels, pred)
    assert cp == pytest.approx(10 / 12) and cr == 1.0 and cf == pytest.approx(20 / 22)
    bp, br, bf = nb.block_f1(labels, pred)
    assert bp == 0.5 and br == 1.0 and bf == pytest.approx(2 / 3)
    # All-zero gold: empty pred scores 1, non-empty pred scores 0
    assert nb.char_f1(blocks, [0, 0], [False, False]) == (1.0, 1.0, 1.0)
    assert nb.char_f1(blocks, [0, 0], [True, False]) == (0.0, 0.0, 0.0)
    # Non-empty gold with empty pred scores 0
    assert nb.char_f1(blocks, [1, 0], [False, False]) == (0.0, 0.0, 0.0)


@pytest.fixture
def neutral_data(tmp_path, monkeypatch):
    rows = []
    for i, pt in enumerate(nb.PAGE_TYPES):
        rows.append({"track_id": f"tr-{i}", "fold": "train", "page_type": pt,
                     "group": "en", "lang": "en", "url": f"https://tr{i}.example/",
                     "blocks": ["header", "body text here"], "labels": [0, 1]})
        rows.append({"track_id": f"va-{i}", "fold": "val", "page_type": pt,
                     "group": "en", "lang": "en", "url": f"https://va{i}.example/",
                     "blocks": ["nav", "main content"], "labels": [0, 1]})
        lang = "en" if i % 2 == 0 else "ja"
        grp = "en" if lang == "en" else "ja_ko"
        rows.append({"track_id": f"te-{i}", "fold": "test", "page_type": pt,
                     "group": grp, "lang": lang, "url": f"https://te{i}.example/",
                     "blocks": ["nav", "x" * 20], "labels": [0, 1]})
    (tmp_path / "blocks.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    monkeypatch.setattr(nb, "DATA", tmp_path)
    monkeypatch.setattr(nb, "BLOCKS", tmp_path / "blocks.jsonl")
    return rows


def test_benchmark_folds_scoring_and_subsets(neutral_data):
    b = load_benchmark("neutral")
    assert b.name == "neutral" and b.holdout_groups == () and not b.supports_train_limit
    assert len(b._fold_rows("train")) == 6
    assert len(b._fold_rows("val")) == 6
    assert len(b._fold_rows("test")) == 6
    assert b.subsets("train") == {} and b.subsets("val") == {}

    subs = b.subsets("test")
    assert set(subs) == {*nb.PAGE_TYPES, "en", "non_en"}
    assert all(len(subs[pt]) == 1 for pt in nb.PAGE_TYPES)
    assert len(subs["en"]) == 3 and len(subs["non_en"]) == 3

    probs = {f"te-{i}": [0.1, 0.9] for i in range(6)}
    s = b.score_fold(probs, "test", 0.5)
    assert s["n"] == 6 and s["f1"] == 1.0 and s["block_f1"] == 1.0
    ss = bench_ops.score_subsets(b, probs, "test", 0.5)
    assert set(ss) == {*nb.PAGE_TYPES, "en", "non_en"}
    assert all(v["f1"] == 1.0 for v in ss.values())

    val_pages = [{"tid": f"va-{i}"} for i in range(6)]
    score_val = b.build_val_scorer(val_pages)
    assert score_val(val_pages, [[0.1, 0.9]] * 6) == 1.0
    assert score_val(val_pages, [[0.9, 0.1]] * 6) == 0.0
