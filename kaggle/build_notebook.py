"""Builds kaggle/fashionrec_train.ipynb from the cells below (run: python kaggle/build_notebook.py).

The notebook runs on Kaggle with GPU + Internet on and the H&M competition data attached.
It clones this repository, trains and evaluates everything, exports CLIP to ONNX and,
if Kaggle Secrets are attached, publishes the model to Cloudflare R2 and Neon.
"""
import json
from pathlib import Path

CELLS = [
    ("md", """# Fitted: multimodal fashion recommender (training run)
Trains ALS, LightGCN, a two-tower network with CLIP image + text features, LightGBM and DeepFM rankers
on H&M Personalized Fashion Recommendations, evaluates them on the last week (MAP@12), and exports
everything the API needs.

**Settings needed (right-hand panel):** Accelerator = GPU T4 x2 or P100, Internet = On,
Input = the *H&M Personalized Fashion Recommendations* competition.
**Optional secrets (Add-ons > Secrets):** `R2_ENDPOINT`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`,
`DATABASE_URL` to publish automatically at the end."""),
    ("code", """# ---- settings: change REPO_URL to your GitHub repository ----
REPO_URL = "https://github.com/msaadacf/fashion-recommender.git"
BRANCH = "main"
UPLOAD_IMAGES = True        # upload product thumbnails to R2 (needed once; skipped files are not re-sent)
MODELS_BUCKET = "fashion-models"
IMAGES_BUCKET = "fashion-images"
import datetime
VERSION = "v" + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M")"""),
    ("code", """import os, subprocess, sys
from importlib.metadata import version
subprocess.run(["rm", "-rf", "/tmp/code"])
subprocess.run(["git", "clone", "--depth", "1", "-b", BRANCH, REPO_URL, "/tmp/code"], check=True)
# Keep Kaggle's own GPU build of torch and torchvision: pip may add packages but never swap these two,
# because a torch and torchvision from different builds fail with "operator torchvision::nms does not exist".
with open("/tmp/keep.txt", "w") as f:
    f.write(f"torch=={version('torch')}\\ntorchvision=={version('torchvision')}\\n")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-c", "/tmp/keep.txt", "open_clip_torch>=2.24", "implicit>=0.7.2",
                "lightgbm>=4.3", "scikit-learn", "onnx>=1.16", "onnxscript", "onnxruntime", "regex", "psycopg[binary]", "boto3"], check=True)
os.chdir("/tmp/code")
sys.path.insert(0, "/tmp/code/src")
os.environ["PYTHONPATH"] = "/tmp/code/src"
import torch; print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (turn on the GPU accelerator)")"""),
    ("code", """# Full pipeline: prepare -> CLIP embeddings + thumbnails -> retrievers -> rankers -> evaluation -> export.
# Takes roughly 2-3 hours on a T4. Logs stream below.
!cd /tmp/code && python -u -m fashionrec.pipeline.train_all --config configs/full.yaml"""),
    ("code", """# Export the CLIP encoders to ONNX for the API (verifies tokenizer, preprocessing and outputs).
!cd /tmp/code && python -u -m fashionrec.pipeline.export_clip --config configs/full.yaml"""),
    ("code", """import json
m = json.load(open("/kaggle/working/artifacts/metrics.json"))
for section in ("rankers", "retrievers", "cold_start", "test_candidates"):
    print(section, json.dumps(m[section], indent=1))"""),
    ("code", """# Publish to R2 + Neon if the secrets are attached (otherwise the GitHub retrain workflow does it).
try:
    from kaggle_secrets import UserSecretsClient
    sec = UserSecretsClient()
    for k in ("R2_ENDPOINT", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "DATABASE_URL"):
        os.environ[k] = sec.get_secret(k)
    have_secrets = True
except Exception as e:
    print("secrets not available, skipping publish:", e)
    have_secrets = False

if have_secrets:
    if UPLOAD_IMAGES:
        subprocess.run([sys.executable, "scripts/upload_r2.py", "images", "--src", "/tmp/work/thumbs",
                        "--bucket", IMAGES_BUCKET], check=True)
    subprocess.run([sys.executable, "scripts/load_postgres.py", "--artifacts", "/kaggle/working/artifacts"], check=True)
    subprocess.run([sys.executable, "scripts/upload_r2.py", "publish", "--src", "/kaggle/working/artifacts",
                    "--bucket", MODELS_BUCKET, "--version", VERSION], check=True)
    print("published", VERSION, "- restart the Cloud Run service (or run the deploy workflow) to load it")"""),
]


def build(out: Path) -> None:
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                       "language_info": {"name": "python"}}, "cells": []}
    for i, (kind, src) in enumerate(CELLS):
        cell = {"cell_type": "markdown" if kind == "md" else "code", "id": f"c{i}", "metadata": {},
                "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        nb["cells"].append(cell)
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    build(Path(__file__).parent / "fashionrec_train.ipynb")
