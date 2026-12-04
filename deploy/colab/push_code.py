"""Stage a local code snapshot to $HF_RESULTS_DATASET for a Colab runner.

Reuses build_code_tar / train_env from deploy/pod/launch.py and upload_snapshot /
require_private from deploy/pod/_runpod.py so uncommitted local changes can run on Colab
without pushing a git branch.

    python deploy/colab/push_code.py --spec experiments/neutral-base.yaml
    python deploy/colab/push_code.py --spec experiments/wmb-mini.yaml --smoke
    python deploy/colab/push_code.py --bench predict --args "--model wmb-311m-10 --push"
"""
import argparse
import hashlib
import io
import json
import os
import sys
import tarfile
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "deploy" / "pod"))

from _runpod import env_or_die, require_private, upload_snapshot  # noqa: E402
from launch import ALL_BOARDS, _flag, train_env  # noqa: E402
from trainers import runs  # noqa: E402


def build_colab_tar():
    """Repo code + deploy/colab + tools needed by the Colab runner."""
    def keep(ti):
        parts = ti.name.split("/")
        if "__pycache__" in parts or ti.name.endswith((".pyc", ".bak")):
            return None
        if parts[0] == "vendors" and "data" in parts[1:]:
            return None
        return ti
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name in ("pyproject.toml", "core", "vendors", "trainers", "bench", "experiments",
                     "tools", "export", "deploy/colab"):
            p = ROOT / name
            if p.exists():
                tf.add(p, arcname=name, filter=keep)
    blob = buf.getvalue()
    return blob, f"wmb-{hashlib.sha256(blob).hexdigest()[:8]}.tar.gz"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--spec", help="experiments/<name>.yaml to train on Colab")
    ap.add_argument("--bench", choices=["stages", "predict", "gpu_throughput"],
                    help="run a bench harness instead of a trainer")
    ap.add_argument("--args", default="", help="bench harness args")
    ap.add_argument("--smoke", action="store_true", help="1-epoch smoke run")
    ap.add_argument("--distill-prefix", default=None,
                    help="optional HTMLSIFT_DISTILL_PREFIX to forward into colab_cfg.json")
    args = ap.parse_args()
    if bool(args.spec) == bool(args.bench):
        ap.error("pass exactly one of --spec or --bench")
    if args.smoke and not args.spec:
        ap.error("--smoke requires --spec")

    load_dotenv()
    require_private(env_or_die("HF_RESULTS_DATASET"), "dataset")
    blob, snapshot = build_colab_tar()

    if args.spec:
        runs.preflight()
        launch_id = runs.new_id()
        git_sha, git_dirty = runs.git_provenance()
        run_name, boards, env = train_env(args.spec, args.smoke, launch_id, (git_sha, git_dirty))
        if "HF_MODELS_REPO" in env:
            require_private(env["HF_MODELS_REPO"], "model")
        cfg = {
            "CODE_SNAPSHOT": snapshot,
            "RUN_NAME": run_name,
            "BOARDS": boards.replace(",", " "),
            "ENTRY": env["ENTRY"],
            "CHECK": env["CHECK"],
            "LAUNCH": env["LAUNCH"],
            "GIT_SHA": env["GIT_SHA"],
            "GIT_DIRTY": env["GIT_DIRTY"],
            "EXTRA": env.get("EXTRA", ""),
        }
        if distill_prefix := (args.distill_prefix or os.environ.get("HTMLSIFT_DISTILL_PREFIX")):
            cfg["HTMLSIFT_DISTILL_PREFIX"] = distill_prefix
    else:
        require_private(env_or_die("HF_MODELS_REPO"), "model")
        git_sha, git_dirty = runs.git_provenance()
        boards = ((_flag(args.args, "--boards") or _flag(args.args, "--benchmark") or ALL_BOARDS)
                  if args.bench == "predict" else "wmb")
        harness = (f"bench/accuracy/{args.bench}.py" if args.bench == "predict"
                   else f"bench/speed/{args.bench}.py")
        cfg = {
            "CODE_SNAPSHOT": snapshot,
            "RUN_NAME": f"bench-{args.bench}",
            "BOARDS": boards.replace(",", " "),
            "ENTRY": f"{harness} {args.args}".strip(),
            "CHECK": "",
            "LAUNCH": "",
            "GIT_SHA": git_sha,
            "GIT_DIRTY": "1" if git_dirty else "0",
            "EXTRA": "",
        }

    upload_snapshot(blob, snapshot)
    print(f"Uploaded code/{snapshot} ({len(blob) / 1024:.0f} KB) to {env_or_die('HF_RESULTS_DATASET')}\n")
    print("Colab run config (save as /content/colab_cfg.json):")
    print(json.dumps(cfg, indent=2))


if __name__ == "__main__":
    main()
