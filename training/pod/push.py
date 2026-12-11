"""Upload code + ROI data to a private Hugging Face dataset repo so a RunPod pod can pull it (the pod tools cannot move files).

    python training/pod/push.py --repo <hf-user>/mute-caveman-vsr

Needs HF_TOKEN (write) in the environment or in .env at the repo root. Uploads:
  code.tar.gz                       training/{pipeline,model,pod} (no exp/, no caches)
  data/slices*.json, roi_*.npy      everything the trainer reads from data/processed/vsr (incl. the legacy 3-min clip)
"""
import argparse
import os
import tarfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed/vsr"


def token():
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    for l in (ROOT / ".env").read_text().splitlines():
        if l.startswith("HF_TOKEN="):
            return l.split("=", 1)[1].strip()
    raise SystemExit("HF_TOKEN missing (env or .env)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    a = ap.parse_args()
    api = HfApi(token=token())
    api.create_repo(a.repo, repo_type="dataset", private=True, exist_ok=True)
    tar = ROOT / "data/interim/code.tar.gz"
    with tarfile.open(tar, "w:gz") as t:
        for d in ("pipeline", "model", "pod"):
            t.add(ROOT / "training" / d, arcname=f"training/{d}", filter=lambda i: None if "__pycache__" in i.name else i)
    api.upload_file(path_or_fileobj=str(tar), path_in_repo="code.tar.gz", repo_id=a.repo, repo_type="dataset")
    files = sorted(DATA.glob("slices*.json")) + sorted(DATA.glob("take_stats.json")) + sorted(DATA.glob("roi_*.npy"))
    for f in files:
        print("uploading", f.name, f"{f.stat().st_size / 1e6:.0f} MB", flush=True)
        api.upload_file(path_or_fileobj=str(f), path_in_repo=f"data/{f.name}", repo_id=a.repo, repo_type="dataset")
    print("done ->", a.repo)


if __name__ == "__main__":
    main()
