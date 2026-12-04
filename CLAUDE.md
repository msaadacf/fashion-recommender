# Fitted: notes for Claude Code

Multimodal fashion recommender on the H&M Kaggle dataset: ALS, LightGCN, a two-tower network with CLIP
features, LightGBM and DeepFM rankers, served by FastAPI. The full walkthrough is docs/GUIDE.md.

## The owner's machine
- Windows 11/10 laptop (Dell Latitude 9420, Intel CPU, no NVIDIA GPU), PowerShell.
- Project folder: `C:\Users\FG TECH\Desktop\fashion-recommender` (the path has a space: always quote it).
- Python 3.12 (or 3.13, which setup uses if 3.12 is missing; both tested) in `.venv`, created by `.\fr setup`. Never install packages globally.

## Commands (run from the project folder in PowerShell)
- `.\fr setup` creates .venv and installs requirements-dev.txt plus the package in editable mode.
- `.\fr sample`, `.\fr train`, `.\fr serve` (http://localhost:8080), `.\fr test`.
- `.\fr python <args>` runs any Python command inside .venv (for example scripts\load_postgres.py).
- The Makefile is the macOS/Linux equivalent; it does not work on Windows.

## Where things run
- Laptop: the synthetic sample only (configs/sample.yaml). Real training needs a GPU and runs on Kaggle
  (kaggle/fashionrec_train.ipynb, built from kaggle/build_notebook.py; configs/full.yaml).
- Cloud: Cloud Run (API image from Dockerfile, no PyTorch), Neon Postgres + pgvector, Cloudflare R2.
  GitHub Actions in .github/workflows do CI, deploy, monthly retrain and daily monitoring.

## Rules
- Secrets (DATABASE_URL, R2 keys, the Google key file) never go in the repository or in chat.
  Locally they live only in the PowerShell window (`$env:NAME = "..."`) or in `.env`, which is git-ignored.
- Keep requirements pinned; run `.\fr test` after any change. Text files are read and written as UTF-8.
- torch and torchvision must come from the same build (both from PyPI, or both from the PyTorch CPU index as in
  ci.yml); a mixed pair fails with "operator torchvision::nms does not exist".
- .gitignore anchors `/data/` and `/artifacts/` to the top folder; an unanchored `data/` would drop src/fashionrec/data.
- The Kaggle notebook stays thin: it clones the repo, installs requirements-kaggle.txt (pinned to the same versions as
  requirements-train/serve, with Kaggle's own torch and torchvision held fixed), runs `fashionrec.preflight`, then each
  step through `run()`, which stops the notebook when a step fails. Never use `!` shell cells (they don't stop it).
  After editing kaggle/build_notebook.py run `.\fr notebook`; tests/test_kaggle.py fails if the .ipynb is stale.
- Raw data is found through `cfg.raw` (fashionrec/data/locate.py), which searches /kaggle/input when Kaggle moves the
  competition folder (it moved to /kaggle/input/competitions/<slug>/ in 2026). Don't read `cfg.data.raw_dir` directly.
- Cloud Run's disk is memory and the service has 2 GiB (MEMORY / MEMORY_MB at the top of deploy.yml). The full model's
  large files (CLIP ONNX, img/txt/item vectors, LARGE in serving/artifacts.py) must be opened through `large_file`,
  which downloads one at a time from R2 and deletes it after loading; startup peaks at about 1.5 GB. Normalise vectors
  in place (`_unit_rows`), never with a full-size temporary. scripts/check_model.py runs before each deploy and stops it
  when the published model is missing, incomplete or too big; tests/test_cloud_memory.py covers all of this.
- In static/index.html, `el.onkeydown = e => e.key === "Enter" && go()` returns false for every other key, which
  cancels it: nothing can be typed. Write handlers with braces. tests/test_end_to_end.py checks this.
- In the cloud the CLIP encoder must load (no silent fallback to the dev encoder), and downloads from R2 are retried.
  scripts/smoke_test.py runs after each deploy: encoder, text search, photo search, product pictures. Pictures are
  checked in R2 with HEAD (r2.dev refuses GitHub's machines with 403, so a public download only warns).
- Search, similar items and new-shopper picks use `store.shown` (on sale and with a photo). A product without a
  photo has its text vector as its image vector, which outscores every real photo in a text search.
- All page text is in static/index.html (reason labels in serving/reasons.py); docs/GUIDE.md Part 15 tells the owner
  where each piece is, so update it when page text moves or changes.
