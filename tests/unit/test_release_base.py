"""Unit: tools/release.py cmd_base writes zscore stats into base/manifest.json when the
keeper carries them, and omits zscore for text-only keepers. Offline: HF/model loads
are stubbed."""
import json
from types import SimpleNamespace

import numpy as np

from tools import release


class _Cfg:
    def __init__(self, n_layers=2):
        self.num_hidden_layers = n_layers
        self.layer_types = ["full_attention"] * n_layers

    def save_pretrained(self, out):
        (out / "saved_layers.txt").write_text(str(self.num_hidden_layers), encoding="utf-8")


class _Module:
    def __init__(self, hidden_size=16):
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.loaded = None

    def load_state_dict(self, state):
        self.loaded = state


def _stub_release(monkeypatch, tmp_path, ck):
    monkeypatch.setattr(release, "ROOT", tmp_path)
    monkeypatch.setattr(release, "resolve_ckpt", lambda ref, dev: ck)
    monkeypatch.setattr(release.AutoConfig, "from_pretrained",
                        lambda src: _Cfg(ck["layers"] if src == tmp_path / "data" / "bundles" / "base" else 6))
    monkeypatch.setattr(release, "_write_tokenizer",
                        lambda model, out: (out / "tokenizer.json").write_text("{}", encoding="utf-8"))
    monkeypatch.setattr(release, "build_encoder", lambda model, n: _Module(16))
    monkeypatch.setattr(release, "build_head", lambda kind, d_in, hidden: _Module(hidden))


def test_cmd_base_writes_zscore_when_present(monkeypatch, tmp_path):
    mean = np.array([1.25, -0.5], dtype=np.float32)
    std = np.array([2.0, 0.75], dtype=np.float32)
    ck = {
        "model": "ibm-granite/granite-embedding-311m-multilingual-r2",
        "layers": 2,
        "feats": "ABC",
        "hidden": 256,
        "cap": 0,
        "encoder": {"w": 1},
        "head_state": {"h": 2},
        "zscore": ([0, 1], mean, std),
    }
    _stub_release(monkeypatch, tmp_path, ck)
    release.cmd_base(push=False)

    manifest = json.loads(
        (tmp_path / "data" / "bundles" / "base" / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["mode"] == "base"
    assert manifest["feats"] == "ABC"
    assert manifest["zscore"] == {"mean": [1.25, -0.5], "std": [2.0, 0.75]}


def test_cmd_base_omits_zscore_for_text_only_keeper(monkeypatch, tmp_path):
    ck = {
        "model": "ibm-granite/granite-embedding-311m-multilingual-r2",
        "layers": 2,
        "feats": None,
        "hidden": 256,
        "cap": 0,
        "encoder": {"w": 1},
        "head_state": {"h": 2},
    }
    _stub_release(monkeypatch, tmp_path, ck)
    release.cmd_base(push=False)

    manifest = json.loads(
        (tmp_path / "data" / "bundles" / "base" / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["mode"] == "base"
    assert manifest["feats"] is None
    assert "zscore" not in manifest
