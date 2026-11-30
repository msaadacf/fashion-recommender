# Fitted: a multimodal fashion recommender, built end to end

A production-style recommendation system for consumer fashion, trained on the 31 million purchases,
1.4 million customers and 105k product photos of the
[H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations)
dataset and served as a live web app. It is not built on an LLM: it is a classic two-stage
retrieval + ranking stack, the kind used in production at retailers and marketplaces.

**What a user can do in the app**

The app has two views. The shop is what shoppers see; the team view (the "Team tools" link at the
bottom of the page, or `/#team`) is for merchandising, marketing and the data team, and can be locked
with a team key.

| View | Tab | What it does | Model behind it |
|---|---|---|---|
| Shop | For you | Top 12 picks for a signed-in customer (the demo lets you pick one), each with a reason ("Bought before", "Matches your style") | candidates from ALS, LightGCN, two-tower and repurchase, ordered by a LightGBM or DeepFM ranker (A/B split) |
| Shop | New shopper | Heart a few items, get personal picks instantly (user cold start) | two-tower user tower run live in the API (ONNX) |
| Shop | Shop by photo | Upload an outfit photo, get the closest products on sale | CLIP image encoder + vector search |
| Shop | Search | "black wool coat" finds matching photos | CLIP text encoder, cross-modal search |
| Team | Campaign targeting | For a product (including brand-new ones with no sales), the best customers to email who haven't bought it yet, their age mix, CSV export | two-tower item vector vs. customer vectors in pgvector (HNSW) |
| Team | Model report | Offline metrics, cold-start ablation, feature importance, live CTR per ranker | `metrics.json` + event log |

## Architecture

```mermaid
flowchart LR
  subgraph Kaggle GPU notebook [Training: Kaggle GPU, monthly via GitHub Actions]
    A[H&M CSVs + 105k photos] --> B[prepare: last 12 weeks, 200k customers]
    B --> C[CLIP ViT-B/32 image + text embeddings]
    B --> D1[ALS matrix factorization]
    B --> D2[LightGCN on customer-article graph]
    C --> D3[Two-tower with image/text/attribute features]
    B --> D4[Repurchase + trending]
    D1 & D2 & D3 & D4 --> E[~120 candidates per customer + 38 features]
    E --> F1[LightGBM LambdaRank]
    E --> F2[DeepFM, written in PyTorch]
    F1 & F2 --> G[batch top-12 per customer]
  end
  G --> N[(Neon Postgres + pgvector)]
  C --> R[(Cloudflare R2: model files, thumbnails)]
  D3 --> N
  R --> API
  N --> API[FastAPI on Cloud Run: ONNX CLIP + user tower]
  API --> UI[Web app]
  UI -- clicks / impressions --> N
```

Two-stage design: cheap retrievers each propose candidates (high recall), a feature-rich ranker orders
them (high precision). Training is split by time exactly like the competition: rankers learn on week
T-1, everything is scored on week T which no model has seen, then models are refit on all data for
serving.

## Results

Filled in by the training run (`artifacts/metrics.json`, also shown in the app's Model report tab).
Metric: MAP@12 on the last week of data, the official H&M metric.

| Model | MAP@12 | Recall@12 |
|---|---|---|
| Trending items baseline | _run_ | _run_ |
| Repurchase + trending | _run_ | _run_ |
| ALS | _run_ | _run_ |
| LightGCN | _run_ | _run_ |
| Two-tower (CLIP image + text) | _run_ | _run_ |
| **LightGBM ranker** | _run_ | _run_ |
| **DeepFM ranker** | _run_ | _run_ |

Cold start (recall@10 when ranking articles that had zero sales before the test week):
attributes only vs. + CLIP text vs. + CLIP image: _run_.

## Stack (all free tiers, no time limit)

| Piece | Service | Why |
|---|---|---|
| Training | Kaggle notebooks (free GPU, ~30 h/week) | the data lives there, no download needed |
| API + UI | Google Cloud Run, request-based billing, scale to zero | 180k vCPU-s and 2M requests free per month |
| Container registry | Google Artifact Registry | 0.5 GB free; the API image is ~210 MB because it has no PyTorch |
| Database + vector search | Neon Postgres with pgvector (HNSW) | free plan, scales to zero |
| Files | Cloudflare R2 | 10 GB free, no egress fees |
| CI/CD, retraining, monitoring | GitHub Actions | free for public repos |

## Run it on your laptop in 15 minutes (synthetic sample, no accounts)

Windows (PowerShell, in the project folder; needs the Python install manager from python.org):
```powershell
.\fr setup      # installs Python 3.12 if needed, creates .venv, installs everything
.\fr sample     # 4,000 customers, 1,091 articles with drawn photos
.\fr train      # all models, evaluation and export, a few minutes on a laptop CPU
.\fr serve      # then open http://localhost:8080
.\fr test
```

macOS / Linux:
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt && pip install -e . --no-deps
make sample && make train && make serve
make test
```

The sample generator writes data in the exact H&M schema (with drawn product photos), so the same
code runs on the real dataset by switching to `configs/full.yaml`.

The full setup (Kaggle training, R2, Neon, Cloud Run, GitHub Actions), written for Windows, is in
[docs/GUIDE.md](docs/GUIDE.md).

## Repository map

```
src/fashionrec/
  data/        prepare.py (raw CSV -> parquet), synth.py (sample generator)
  features/    encoders.py (CLIP / dev), embed_items.py (image + text vectors, thumbnails)
  models/      als.py, lightgcn.py, two_tower.py, baselines.py, candidates.py (38 features), rankers.py (LightGBM, DeepFM)
  eval/        metrics.py (MAP@12, recall, NDCG)
  pipeline/    train_all.py (folds, training, evaluation), export.py, export_clip.py (ONNX)
  serving/     app.py (FastAPI), store.py (local / Postgres), clip_runtime.py (ONNX CLIP + tokenizer), static/index.html
configs/       sample.yaml, full.yaml
db/schema.sql  Postgres + pgvector schema
scripts/       load_postgres.py, upload_r2.py, windows/tasks.ps1 (behind the fr.cmd shortcut)
kaggle/        training notebook + kernel metadata for the Kaggle API
.github/       ci, deploy, retrain (monthly), monitor (daily)
tests/         end-to-end test: train -> evaluate -> export -> serve
```

## Screenshots (synthetic sample run)

These come from the built-in sample data with drawn product photos; replace them with screenshots of
your live app after the first real training run.

| For you | Shop by photo |
|---|---|
| ![For you](docs/screenshots/sample-for-you.png) | ![Shop by photo](docs/screenshots/sample-shop-by-photo.png) |
| **Campaign targeting** | **Model report** |
| ![Targeting](docs/screenshots/sample-targeting.png) | ![Report](docs/screenshots/sample-model-report.png) |
