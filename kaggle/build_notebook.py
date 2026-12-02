"""Builds kaggle/fashionrec_train.ipynb from the cells below (run: python kaggle/build_notebook.py).

The notebook runs on Kaggle with GPU + Internet on and the H&M competition data attached.
It clones this repository, checks the settings (fashionrec/preflight.py), trains and evaluates
everything, exports CLIP to ONNX and, with PUBLISH = True, publishes to Cloudflare R2 and Neon.
Keep the cells thin: logic belongs in the repository, so a fix is a git push, not a notebook re-import.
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
**Secrets (Add-ons > Secrets, each one attached to this notebook):** `R2_ENDPOINT`, `R2_ACCESS_KEY_ID`,
`R2_SECRET_ACCESS_KEY`, `DATABASE_URL`, to publish at the end. Without them, set `PUBLISH = False`.

The third cell checks all of this in about a minute and stops with a list of what to fix,
so a wrong setting never costs a 3-hour run. Any failing step stops the notebook at that step."""),
    ("code", """# ---- settings ----
REPO_URL = "https://github.com/msaadacf/fashion-recommender.git"
BRANCH = "main"
CONFIG = "configs/full.yaml"
PUBLISH = True              # upload pictures + model to R2 and load Neon at the end (needs the 4 secrets)
UPLOAD_IMAGES = True        # upload product thumbnails to R2 (needed once; files already there are skipped)
MODELS_BUCKET = "fashion-models"
IMAGES_BUCKET = "fashion-images"
import datetime
VERSION = "v" + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M")"""),
    ("code", """# Download the code, install the extra libraries, define run() for the steps below.
import os, subprocess, sys
from importlib.metadata import version

def run(*cmd):
    \"\"\"Run one step from the code folder, show its log here, and stop the notebook if it fails.\"\"\"
    cmd = [str(c) for c in cmd]
    print("$", " ".join(["python"] + cmd[1:] if cmd[0] == sys.executable else cmd), flush=True)
    env = dict(os.environ, PYTHONPATH="/tmp/code/src", PYTHONUNBUFFERED="1", PIP_DISABLE_PIP_VERSION_CHECK="1",
               PYTHON_COLORS="0", NO_COLOR="1")   # plain text: Kaggle's log shows colour codes as junk
    p = subprocess.Popen(cmd, cwd="/tmp/code", env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for line in iter(p.stdout.readline, b""):
        sys.stdout.write(line.decode("utf-8", "replace"))
        sys.stdout.flush()
    if p.wait() != 0:
        raise RuntimeError(f"This step failed (exit code {p.returncode}). The cause is in the lines just above.")

subprocess.run(["rm", "-rf", "/tmp/code"], check=True)
r = subprocess.run(["git", "clone", "--depth", "1", "-b", BRANCH, REPO_URL, "/tmp/code"], capture_output=True, text=True)
if r.returncode != 0:
    raise RuntimeError("Could not download the code from GitHub:\\n" + r.stderr + "\\nCheck that Internet is On "
                       "(right-hand panel; needs a verified phone), the repository is public, and REPO_URL is right.")
print(subprocess.run(["git", "-C", "/tmp/code", "log", "-1", "--format=code: %h %s (%cd)"], capture_output=True, text=True).stdout)
# Keep Kaggle's own GPU build of torch and torchvision: pip may add packages but never swap these two,
# because a torch and torchvision from different builds fail with "operator torchvision::nms does not exist".
with open("/tmp/keep.txt", "w") as f:
    f.write(f"torch=={version('torch')}\\ntorchvision=={version('torchvision')}\\n")
run(sys.executable, "-m", "pip", "install", "-q", "-c", "/tmp/keep.txt", "-r", "requirements-kaggle.txt")
sys.path.insert(0, "/tmp/code/src")
from fashionrec.config import load_config
cfg = load_config(f"/tmp/code/{CONFIG}")
ARTIFACTS, THUMBS = os.path.join("/tmp/code", cfg.artifacts_dir), os.path.join("/tmp/code", cfg.data.work_dir, "thumbs")"""),
    ("code", """# Check everything before training: data attached, pictures there, GPU on, and (if PUBLISH) the secrets,
# Neon and R2. Stops here with a list of what to fix.
if PUBLISH:
    from kaggle_secrets import UserSecretsClient
    for k in ("R2_ENDPOINT", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "DATABASE_URL"):
        try:
            os.environ[k] = UserSecretsClient().get_secret(k)
        except Exception:
            os.environ.pop(k, None)    # not attached; the check below says so
    buckets = [MODELS_BUCKET] + ([IMAGES_BUCKET] if UPLOAD_IMAGES else [])
    run(sys.executable, "-m", "fashionrec.preflight", "--config", CONFIG, "--publish", "--buckets", *buckets)
else:
    run(sys.executable, "-m", "fashionrec.preflight", "--config", CONFIG)"""),
    ("code", """# Full pipeline: prepare -> CLIP embeddings + thumbnails -> retrievers -> rankers -> evaluation -> export.
# Takes roughly 2-3 hours on a T4. Logs stream below.
run(sys.executable, "-u", "-m", "fashionrec.pipeline.train_all", "--config", CONFIG)"""),
    ("code", """# Export the CLIP encoders to ONNX for the API (verifies tokenizer, preprocessing and outputs).
run(sys.executable, "-u", "-m", "fashionrec.pipeline.export_clip", "--config", CONFIG)"""),
    ("code", """import json
with open(os.path.join(ARTIFACTS, "metrics.json")) as f:
    m = json.load(f)
for section in ("rankers", "retrievers", "cold_start", "test_candidates"):
    print(section, json.dumps(m[section], indent=1))"""),
    ("code", """# Publish: pictures to R2, customers and recommendations to Neon, then the model version to R2.
if PUBLISH:
    if UPLOAD_IMAGES:
        run(sys.executable, "scripts/upload_r2.py", "images", "--src", THUMBS, "--bucket", IMAGES_BUCKET)
    run(sys.executable, "scripts/load_postgres.py", "--artifacts", ARTIFACTS)
    run(sys.executable, "scripts/upload_r2.py", "publish", "--src", ARTIFACTS, "--bucket", MODELS_BUCKET, "--version", VERSION)
    print("published", VERSION, "- run the deploy workflow on GitHub (or restart Cloud Run) to load it")
else:
    print("PUBLISH = False: the model is in this notebook's Output tab (artifacts folder); guide 11.4 publishes it")"""),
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
