"""Headless Colab runner: fetch code snapshot, run setup.sh + ENTRY, push logs to HF.

Stages /content/repo from $HF_RESULTS_DATASET/code/<CODE_SNAPSHOT>, runs
deploy/colab/setup.sh fail-fast, executes ENTRY with /content/venv/bin/python,
tees output to /content/run.log, and uploads run.log + run_meta.json under
logs/<RUN_NAME>/ in $HF_RESULTS_DATASET on exit.

    python /content/run.py --cfg /content/colab_cfg.json
"""
import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path


def _load_env(path: Path) -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def _run_logged(cmd: list[str], cwd: Path, env: dict[str, str], log_f) -> None:
    proc = subprocess.Popen(
        cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        log_f.write(line)
        log_f.flush()
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cfg", default="/content/colab_cfg.json", help="JSON config path")
    ap.add_argument("--env", default="/content/.env", help=".env file path")
    args = ap.parse_args()

    _load_env(Path(args.env))
    cfg = json.loads(Path(args.cfg).read_text(encoding="utf-8"))
    repo_id = os.environ["HF_RESULTS_DATASET"]
    token = os.environ["HF_TOKEN"]
    run_name = cfg["RUN_NAME"]

    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"])
        from huggingface_hub import HfApi, hf_hub_download

    tar_path = hf_hub_download(
        repo_id, f"code/{cfg['CODE_SNAPSHOT']}", repo_type="dataset", token=token,
    )
    repo_dir = Path("/content/repo")
    if repo_dir.exists():
        shutil.rmtree(repo_dir)
    repo_dir.mkdir(parents=True)
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(repo_dir, filter="data")

    log_path = Path("/content/run.log")
    meta_path = Path("/content/run_meta.json")
    t0 = time.time()
    exit_code = 1
    env = {
        **os.environ,
        "REPO_DIR": str(repo_dir),
        "VENV_DIR": "/content/venv",
        "CODE_SNAPSHOT": cfg.get("CODE_SNAPSHOT", ""),
        "BOARDS": cfg.get("BOARDS", ""),
        "CHECK": cfg.get("CHECK", ""),
        "EXTRA": cfg.get("EXTRA", ""),
        "ALLOW_CPU": str(cfg.get("ALLOW_CPU", "")),
        "LAUNCH": cfg.get("LAUNCH", ""),
    }
    if cfg.get("GIT_SHA"):
        env["GIT_SHA"] = cfg["GIT_SHA"]
        env["GIT_DIRTY"] = cfg.get("GIT_DIRTY", "0")
    if cfg.get("HTMLSIFT_DISTILL_PREFIX"):
        env["HTMLSIFT_DISTILL_PREFIX"] = cfg["HTMLSIFT_DISTILL_PREFIX"]

    try:
        with log_path.open("w", encoding="utf-8", buffering=1) as log_f:
            _run_logged(["bash", "deploy/colab/setup.sh"], repo_dir, env, log_f)
            _run_logged(["/content/venv/bin/python", "-u", *shlex.split(cfg["ENTRY"])], repo_dir, env, log_f)
        exit_code = 0
    except subprocess.CalledProcessError as e:
        exit_code = e.returncode
        raise
    finally:
        meta = {
            "run_name": run_name,
            "exit_code": exit_code,
            "duration_s": round(time.time() - t0, 1),
            "boards": cfg.get("BOARDS", ""),
            "entry": cfg.get("ENTRY", ""),
            "git_sha": cfg.get("GIT_SHA", ""),
            "git_dirty": cfg.get("GIT_DIRTY", ""),
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        api = HfApi(token=token)
        for p in (log_path, meta_path):
            if p.exists():
                api.upload_file(
                    path_or_fileobj=str(p),
                    path_in_repo=f"logs/{run_name}/{p.name}",
                    repo_id=repo_id,
                    repo_type="dataset",
                )


if __name__ == "__main__":
    main()
