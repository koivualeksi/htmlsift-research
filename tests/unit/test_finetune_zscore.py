"""Unit: finetune with feats carries train-fold z-score stats in ckpt.pt and reuses
a keeper's stats on init, matching table's carried_features contract.
"""
import numpy as np
import pytest

from core.training import _ORDER, GROUPS
from trainers.recipes import finetune
from vendors.shared import bench_ops

K = sum(len(GROUPS[g]) for g in _ORDER)


class _Bench:
    def __init__(self, raw, train_ids):
        self.raw, self.train_ids = raw, train_ids

    def raw_features(self):
        return self.raw

    def load_features(self, g):
        return bench_ops.load_features(self.raw, self.train_ids, g)

    def feature_stats(self, g):
        return bench_ops.feature_stats(self.raw, self.train_ids, g)


def test_finetune_feats_full_and_subset_match_carried_features():
    rng = np.random.default_rng(0)
    raw = {f"t{i}": (rng.standard_normal((5, K)) * (1 + i)).astype(np.float32)
           for i in range(20)}
    b = _Bench(raw, sorted(raw))

    z_full, stats_full = finetune._feats({"feats": "ABC"}, b, None)
    scored_full = bench_ops.carried_features(b, {"feats": "ABC", "zscore": stats_full})
    for t in raw:
        assert np.allclose(scored_full[t], z_full[t], atol=1e-5)

    sub = ["t0", "t1", "t2"]
    z_sub, stats_sub = finetune._feats({"feats": "ABC"}, b, sub)
    scored_sub = bench_ops.carried_features(b, {"feats": "ABC", "zscore": stats_sub})
    for t in raw:
        assert np.allclose(scored_sub[t], z_sub[t], atol=1e-5)
    assert not np.allclose(scored_full["t0"], z_sub["t0"])


def test_finetune_feats_init_reuses_keepers_zscore():
    rng = np.random.default_rng(1)
    raw = {f"t{i}": (rng.standard_normal((5, K)) * (1 + i)).astype(np.float32)
           for i in range(20)}
    keeper_stats = bench_ops.feature_stats(raw, ["t7", "t8", "t9"], "ABC")
    ck = {"feats": "ABC", "zscore": keeper_stats}
    b = _Bench(raw, sorted(raw))

    z, stats = finetune._feats({"feats": "ABC"}, b, None, ck=ck)
    assert stats is keeper_stats
    want = bench_ops.carried_features(b, ck)
    assert all(np.array_equal(z[t], want[t]) for t in raw)


def test_finetune_init_rejects_feature_keeper_without_zscore(monkeypatch):
    monkeypatch.setattr(finetune, "resolve_ckpt", lambda ref, dev: {
        "model": "ibm-granite/granite-embedding-311m-multilingual-r2",
        "layers": 10, "head": "bigru", "cap": 0, "feats": "ABC", "hidden": 256,
    })
    cfg = {"init": "k.pt"}
    arm = {"model": "ibm-granite/granite-embedding-311m-multilingual-r2",
           "layers": 10, "head": "bigru", "cap": 0, "feats": "ABC", "hidden": 256}
    with pytest.raises(ValueError, match="zscore"):
        finetune._init(cfg, arm, "cpu")
