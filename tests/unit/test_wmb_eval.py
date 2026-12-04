"""Unit: vendors/wmb/adapter/eval.py fold_ids('all') returns the union of all splits
without disturbing train/val/test."""
import json

from vendors.wmb.adapter import eval as wmb_eval


def test_fold_ids_all_returns_union(tmp_path, monkeypatch):
    splits = {
        "tr1": {"fold": "train", "source": "full"},
        "tr2": {"fold": "train", "source": "full"},
        "va1": {"fold": "val", "source": "full"},
        "te1": {"fold": "test", "source": "both"},
        "te2": {"fold": "test", "source": "test"},
    }
    p = tmp_path / "splits.json"
    p.write_text(json.dumps(splits), encoding="utf-8")
    monkeypatch.setattr(wmb_eval, "SPLITS", p)

    assert wmb_eval.fold_ids("train") == {"tr1", "tr2"}
    assert wmb_eval.fold_ids("val") == {"va1"}
    assert wmb_eval.fold_ids("test") == {"te1", "te2"}
    assert wmb_eval.fold_ids("all") == set(splits)
