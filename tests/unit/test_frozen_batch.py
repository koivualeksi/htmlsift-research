"""The batched frozen-head forward must be per-block identical to the unbatched
per-page forward -- packed GRU and masked attention make padding a no-op. That
identity is the correctness guarantee behind the batching in trainers.loop: only the
TRAINING numbers move (mini-batch gradient vs per-page SGD); the forward must not.
"""
import numpy as np
import torch
from torch.optim.optimizer import register_optimizer_step_post_hook

from trainers.loop import _batches, _forward
from trainers.objective import Objective
from core.model import build_head

DEV = torch.device("cpu")


def _heads(d):
    return {
        "linear": build_head("linear", d_in=d),
        "bigru": build_head("bigru", d_in=d, hidden=8),
        "transformer": build_head("transformer", d_in=d, d_model=32, nhead=4,
                                  layers=1, window=64),
    }


def _per_page(head, xs):
    with torch.no_grad():
        return [head(torch.from_numpy(x)[None])[0].numpy() for x in xs]


def _batched(head, xs, batch_size, max_len):
    out = [None] * len(xs)
    order = sorted(range(len(xs)), key=lambda i: len(xs[i]))
    with torch.no_grad():
        for idx, packed in _batches(xs, order, batch_size, max_len):
            p = _forward(head, xs, idx, packed, DEV)[0].numpy()
            for r, k in enumerate(idx):
                out[k] = p[r][:len(xs[k])]
    return out


def test_batched_forward_matches_per_page():
    torch.manual_seed(0)
    d = 16
    rng = np.random.default_rng(0)
    xs = [rng.standard_normal((n, d)).astype(np.float32) for n in [5, 17, 1, 40, 8, 8, 23]]
    for kind, head in _heads(d).items():
        head.eval()
        a, b = _per_page(head, xs), _batched(head, xs, batch_size=3, max_len=2048)
        for i, (x, y) in enumerate(zip(a, b)):
            assert x.shape == y.shape, (kind, i, x.shape, y.shape)
            assert np.allclose(x, y, atol=1e-4), (kind, i, float(np.abs(x - y).max()))


def test_train_head_runs():
    # the full batched training path (warmup + grad-clip + masked BCE + val) runs
    # and returns the best epoch plus per-epoch history for every head kind.
    from trainers.loop import train_head
    torch.manual_seed(0)
    d = 16
    rng = np.random.default_rng(2)
    train_x = [rng.standard_normal((n, d)).astype(np.float32) for n in [5, 12, 3, 20]]
    train_y = [(rng.random(len(x)) > 0.5).astype(np.float32) for x in train_x]
    val_x = [rng.standard_normal((n, d)).astype(np.float32) for n in [4, 9]]
    val_pages = list(range(len(val_x)))
    obj = Objective({}, train_y, [np.ones(len(y)) for y in train_y], DEV)

    def score_val(pages, probs):
        return float(np.mean([p.mean() for p in probs]))

    for kind in ("linear", "bigru", "transformer"):
        s = train_head(_heads(d)[kind], train_x, train_y, val_x, val_pages,
                       score_val, DEV, obj, epochs=2, seed=0, batch_size=2)
        assert set(s) == {"best_val", "best_epoch", "history"}
        assert 1 <= s["best_epoch"] <= 2 and len(s["history"]) == 2


def test_ema_scores_and_keeps_the_average():
    # With ema on, the head left behind (the best, here only, epoch's scored state) is the
    # per-step EMA of the raw weights, not the raw weights; the raw ones are recorded after
    # every optimizer step and averaged by hand. torch's EMA starts from the first step's
    # weights, not from the init.
    from trainers.loop import train_head
    torch.manual_seed(0)
    d, decay = 16, 0.9
    rng = np.random.default_rng(4)
    train_x = [rng.standard_normal((n, d)).astype(np.float32) for n in [5, 12, 3, 20, 7]]
    train_y = [(rng.random(len(x)) > 0.5).astype(np.float32) for x in train_x]
    val_x = [rng.standard_normal((n, d)).astype(np.float32) for n in [4, 9]]
    obj = Objective({}, train_y, [np.ones(len(y)) for y in train_y], DEV)
    head = _heads(d)["linear"]
    raw = []
    hook = register_optimizer_step_post_hook(
        lambda *_: raw.append(head.state_dict()["out.weight"].clone()))
    try:
        train_head(head, train_x, train_y, val_x, list(range(len(val_x))),
                   lambda pages, probs: 0.0, DEV, obj, epochs=1, seed=0, batch_size=1,
                   ema=decay)
    finally:
        hook.remove()
    want = raw[0]
    for w in raw[1:]:
        want = decay * want + (1 - decay) * w
    got = head.state_dict()["out.weight"]
    assert len(raw) == 5 and not torch.allclose(got, raw[-1])
    assert torch.allclose(got, want, atol=1e-6)


def test_frozen_head_persists_nothing(tmp_path, monkeypatch):
    # §4 cache invariant: frozen-head training holds pooled embeddings in RAM and writes
    # no embedding cache to disk. Run the head-training path (where the embeddings flow)
    # in an isolated cwd and assert it creates no file -- a guard so a future "cache the
    # embeddings" optimization can't silently reintroduce persisted, provenance-crossing
    # state (root CLAUDE.md §4 cache row).
    from trainers.loop import train_head
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)
    d = 16
    rng = np.random.default_rng(3)
    train_x = [rng.standard_normal((n, d)).astype(np.float32) for n in [5, 12, 3]]
    train_y = [(rng.random(len(x)) > 0.5).astype(np.float32) for x in train_x]
    val_x = [rng.standard_normal((n, d)).astype(np.float32) for n in [4, 9]]
    val_pages = list(range(len(val_x)))
    obj = Objective({}, train_y, [np.ones(len(y)) for y in train_y], DEV)

    def score_val(pages, probs):
        return float(np.mean([p.mean() for p in probs]))

    train_head(_heads(d)["bigru"], train_x, train_y, val_x, val_pages,
               score_val, DEV, obj, epochs=2, seed=0, batch_size=2)
    assert not list(tmp_path.iterdir()), [p.name for p in tmp_path.iterdir()]


def test_singleton_long_page_matches():
    # a page longer than max_len is singleton-batched (mask None); the short pages
    # batch together -- both routes must still match per-page.
    torch.manual_seed(0)
    d = 16
    rng = np.random.default_rng(1)
    xs = [rng.standard_normal((n, d)).astype(np.float32) for n in [3, 50, 4]]
    for kind, head in _heads(d).items():
        head.eval()
        a = _per_page(head, xs)
        b = _batched(head, xs, batch_size=8, max_len=10)   # 50-block page singletons
        for x, y in zip(a, b):
            assert np.allclose(x, y, atol=1e-4)


def test_steps_budget_sets_epochs_and_scores_four_times():
    # steps replaces epochs: 4 pages at batch 2 is 2 batches an epoch, so 17 steps is 9
    # epochs (18 steps), scored at epochs 3, 6 and 9. steps=None keeps one score an epoch.
    from trainers.loop import train_head
    torch.manual_seed(0)
    d = 16
    rng = np.random.default_rng(5)
    train_x = [rng.standard_normal((n, d)).astype(np.float32) for n in [5, 12, 3, 20]]
    train_y = [(rng.random(len(x)) > 0.5).astype(np.float32) for x in train_x]
    val_x = [rng.standard_normal((n, d)).astype(np.float32) for n in [4, 9]]
    obj = Objective({}, train_y, [np.ones(len(y)) for y in train_y], DEV)
    for steps, epochs, n_steps, scored in ((17, 4, 18, 3), (None, 2, 4, 2)):
        opt_steps = []
        hook = register_optimizer_step_post_hook(lambda *_: opt_steps.append(1))
        try:
            s = train_head(_heads(d)["linear"], train_x, train_y, val_x,
                           list(range(len(val_x))), lambda pages, probs: 0.0, DEV, obj,
                           epochs=epochs, seed=0, batch_size=2, steps=steps)
        finally:
            hook.remove()
        assert len(opt_steps) == n_steps and len(s["history"]) == scored


def test_ema_warmup_matches_hand_computed():
    # ema_warmup ramps decay as min(decay, (1 + n) / (10 + n)) per step after step 1.
    from trainers.loop import train_head
    torch.manual_seed(0)
    d, decay = 16, 0.999
    rng = np.random.default_rng(6)
    train_x = [rng.standard_normal((n, d)).astype(np.float32) for n in [5, 12, 3, 20, 7]]
    train_y = [(rng.random(len(x)) > 0.5).astype(np.float32) for x in train_x]
    val_x = [rng.standard_normal((n, d)).astype(np.float32) for n in [4, 9]]
    obj = Objective({}, train_y, [np.ones(len(y)) for y in train_y], DEV)
    head = _heads(d)["linear"]
    raw = []
    hook = register_optimizer_step_post_hook(
        lambda *_: raw.append(head.state_dict()["out.weight"].clone()))
    try:
        train_head(head, train_x, train_y, val_x, list(range(len(val_x))),
                   lambda pages, probs: 0.0, DEV, obj, epochs=1, seed=0, batch_size=1,
                   ema=decay, ema_warmup=True)
    finally:
        hook.remove()
    want = raw[0]
    for n, w in enumerate(raw[1:], start=1):
        eff = min(decay, (1 + n) / (10 + n))
        want = eff * want + (1 - eff) * w
    got = head.state_dict()["out.weight"]
    assert len(raw) == 5 and torch.allclose(got, want, atol=1e-6)


def test_cosine_lr_decays_after_warmup():
    from trainers.loop import train_head
    torch.manual_seed(0)
    d = 16
    rng = np.random.default_rng(7)
    train_x = [rng.standard_normal((n, d)).astype(np.float32) for n in [5, 12, 3, 20, 7]]
    train_y = [(rng.random(len(x)) > 0.5).astype(np.float32) for x in train_x]
    val_x = [rng.standard_normal((n, d)).astype(np.float32) for n in [4, 9]]
    obj = Objective({}, train_y, [np.ones(len(y)) for y in train_y], DEV)
    lrs = []
    hook = register_optimizer_step_post_hook(lambda opt, *_: lrs.append(opt.param_groups[0]["lr"]))
    try:
        train_head(_heads(d)["linear"], train_x, train_y, val_x, list(range(len(val_x))),
                   lambda pages, probs: 0.0, DEV, obj, epochs=4, seed=0, batch_size=1,
                   head_lr=2e-3, lr_schedule="cosine")
    finally:
        hook.remove()
    # 20 steps total, warmup = 2: ramps up to 2e-3 then decays monotonically toward 0.
    assert len(lrs) == 20
    assert np.isclose(lrs[0], 1e-3) and np.isclose(lrs[1], 2e-3)
    assert all(lrs[i] > lrs[i + 1] for i in range(1, len(lrs) - 1))
    assert 0.0 < lrs[-1] < 1e-4


def test_batch_order_varies_groups_across_epochs():
    # jitter and random regroup pages each epoch, while default len keeps fixed groups.
    from trainers import loop
    torch.manual_seed(0)
    d = 8
    rng = np.random.default_rng(8)
    train_x = [rng.standard_normal((n, d)).astype(np.float32) for n in [6, 7, 8, 9, 10, 11, 12, 13]]
    train_y = [(rng.random(len(x)) > 0.5).astype(np.float32) for x in train_x]
    val_x = [rng.standard_normal((5, d)).astype(np.float32)]
    obj = Objective({}, train_y, [np.ones(len(y)) for y in train_y], DEV)
    orig = loop._batch_groups
    for mode, should_vary in (("len", False), ("jitter", True), ("random", True)):
        epochs_seen = []

        def spy(lengths, order, bs, ml, mt=1 << 30):
            groups = orig(lengths, order, bs, ml, mt)
            if len(lengths) == len(train_x):
                epochs_seen.append(frozenset(frozenset(idx) for idx in groups))
            return groups

        loop._batch_groups = spy
        try:
            loop.train_head(_heads(d)["linear"], train_x, train_y, val_x, [0],
                            lambda pages, probs: 0.0, DEV, obj, epochs=3, seed=0,
                            batch_size=2, batch_order=mode)
        finally:
            loop._batch_groups = orig
        assert (len(set(epochs_seen)) > 1) is should_vary, mode


def test_singleton_long_page_receives_augmentation():
    # Regression guard: a page longer than max_len (packed=None) must still see augmented inputs.
    from trainers.loop import train_head
    torch.manual_seed(0)
    d = 8 + 33
    train_x = [np.ones((25, d), np.float32)]                 # > max_len=10 -> singleton
    train_y = [np.array([1.0] + [0.0] * 24, np.float32)]
    obj = Objective({"feats": "ABC", "text_drop": 1.0}, train_y, [np.ones(25)], DEV)
    head = _heads(d)["linear"]
    seen = []
    hook = head.register_forward_pre_hook(lambda _, inp: seen.append(inp[0].detach().clone()))
    try:
        train_head(head, train_x, train_y, train_x, [0], lambda pages, probs: 0.0,
                   DEV, obj, epochs=1, seed=0, batch_size=2, max_len=10)
    finally:
        hook.remove()
    # First call is the training forward; text columns (0..7) must be zeroed.
    assert not seen[0][:, :, :8].any() and seen[0][:, :, 8:].all()


def test_lazy_cat_seq_matches_eager_training():
    from trainers.loop import train_head
    from trainers.recipes.table import _CatSeq
    rng = np.random.default_rng(9)
    pages = [{"tid": f"p{i}", "chars": np.ones(n)} for i, n in enumerate([5, 12, 3, 9])]
    emb = [rng.standard_normal((len(p["chars"]), 8)).astype(np.float32) for p in pages]
    z = {p["tid"]: rng.standard_normal((len(p["chars"]), 4)).astype(np.float32) for p in pages}
    eager = [np.concatenate([e, z[p["tid"]]], 1) for p, e in zip(pages, emb)]
    lazy = _CatSeq(pages, emb, z)
    y = [(rng.random(len(p["chars"])) > 0.5).astype(np.float32) for p in pages]
    heads = []
    for xs in (eager, lazy):
        torch.manual_seed(0)
        h = _heads(12)["bigru"]
        obj = Objective({"feats": "ABC", "text_drop": 0.2}, y, [p["chars"] for p in pages], DEV)
        obj.n_feat = 4
        train_head(h, xs, y, xs, pages, lambda p, pr: 0.0, DEV, obj, epochs=2, seed=0, batch_size=2)
        heads.append(h.state_dict())
    for k in heads[0]:
        assert torch.equal(heads[0][k], heads[1][k]), k
