-- Postgres + pgvector schema used by the API in production (Neon).
-- Loaded by: python scripts/load_postgres.py --artifacts <dir>
CREATE EXTENSION IF NOT EXISTS vector;

-- Customers served by the app, with their last purchases (article row indices).
CREATE TABLE IF NOT EXISTS customers (
    customer_id        text PRIMARY KEY,
    cidx               integer NOT NULL,
    age                real,
    age_bucket         smallint,
    club_member_status text,
    n_tx               integer,
    history            integer[]
);

-- Precomputed top-12 per customer and ranker (batch inference output), one row per
-- customer x ranker with arrays, which keeps 200k customers well inside Neon's free storage.
-- reasons are codes into fashionrec/serving/reasons.py REASON_LABELS.
CREATE TABLE IF NOT EXISTS recs (
    customer_id text       NOT NULL,
    model       text       NOT NULL,
    items       integer[]  NOT NULL,
    scores      real[],
    reasons     smallint[],
    PRIMARY KEY (customer_id, model)
);

-- Two-tower customer vectors for campaign targeting (nearest customers to an article vector).
CREATE TABLE IF NOT EXISTS user_vectors (
    customer_id text PRIMARY KEY,
    embedding   vector(64) NOT NULL
);

-- Feedback loop: impressions and clicks, by ranker, for the online A/B test and future CTR models.
CREATE TABLE IF NOT EXISTS events (
    id          bigserial PRIMARY KEY,
    ts          timestamptz NOT NULL DEFAULT now(),
    customer_id text,
    article_id  bigint,
    event       text,
    model       text,
    surface     text
);
CREATE INDEX IF NOT EXISTS events_model_idx ON events (surface, model, event);

-- Model registry: which artifact version is live and how it scored offline.
CREATE TABLE IF NOT EXISTS model_runs (
    id          bigserial PRIMARY KEY,
    created_at  timestamptz NOT NULL DEFAULT now(),
    artifacts   text,
    manifest    jsonb,
    metrics     jsonb
);
