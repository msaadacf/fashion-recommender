# Fitted: a multimodal fashion recommender

I built this fully productionized recommendation system for consumer fashion. It is trained on H&M Fashion dataset that includes 31 million purchases across 1.4 million customers and over 105k product photos of the
[H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations)
dataset. Please have a look at its live web app at: [Fitted](https://fashionrec-d6vo2lqs3a-uc.a.run.app). It's built on a classic two-stage
retrieval + ranking stack recommendation engine, the usual kind that used in production at large retailers and marketplaces.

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
    A[H&M CSVs + 105k photos] --> B[prepare data]
    B --> C[CLIP ViT-B/32 image + text embeddings]
    B --> D1[ALS matrix factorization]
    B --> D2[LightGCN on customer-article graph]
    C --> D3[Two-tower with image/text/attribute features]
    B --> D4[Repurchase + trending]
    D1 & D2 & D3 & D4 --> E[around 120 candidates per customer + 38 features]
    E --> F1[LightGBM LambdaRank]
    E --> F2[DeepFM, written in PyTorch]
    F1 & F2 --> G[batch top-12 per customer]
  end
  G --> N[(Neon Postgres plus pgvector)]
  C --> R[(Cloudflare R2: model files, thumbnails)]
  D3 --> N
  R --> API
  N --> API[FastAPI on Cloud Run: ONNX CLIP plus user tower]
  API --> UI[Web app]
  UI -- clicks / impressions --> N
```

Two-stage design: cheap retrievers each propose candidates (that have high recall), a feature rich ranker orders
them (high precision). Training is split by time exactly like the competition: rankers learn on week
T-1 (where T = present week in dataset timeline), everything is scored on week T which no model has seen, then models are refit on all data for
serving.

## Results

You can see how both LightGBM and DeepFM beat baseline of repurchase+popular across all key metrics.

<img width="932" height="470" alt="image" src="https://github.com/user-attachments/assets/40f2dfea-3a5a-4749-8488-9ee8fef18cba" />


## Stack (I deliberately used stack that came with no cost at all)

| Piece | Service | Why |
|---|---|---|
| Training | Kaggle notebooks (free GPU with 30 h/week) | the data lives there, no download needed |
| API + UI | Google Cloud Run, request-based billing, scale to zero | 180k vCPU-s and 2M requests free per month |
| Container registry | Google Artifact Registry | 0.5 GB free; the API image is ~210 MB because it has no PyTorch |
| Database + vector search | Neon Postgres with pgvector (HNSW) | free plan, scales to zero |
| Files | Cloudflare R2 | 10 GB free, no egress fees |
| CI/CD, retraining, monitoring | GitHub Actions | free for public repos |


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

## Screenshots


<img width="890" height="465" alt="image" src="https://github.com/user-attachments/assets/04e8e784-a0bf-4cdc-9b9c-82afe1ce48cc" />

<img width="914" height="465" alt="image" src="https://github.com/user-attachments/assets/4063c785-9be4-4452-9d9e-ff46d198e238" />

------

<img width="866" height="455" alt="image" src="https://github.com/user-attachments/assets/064d9259-54bc-4006-9c00-88a4c0a4c836" />

