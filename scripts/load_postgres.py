"""Load batch outputs from an artifacts folder into Postgres + pgvector (Neon).

    DATABASE_URL=postgresql://... python scripts/load_postgres.py --artifacts artifacts/sample

Tables are loaded into *_new copies and swapped in one transaction, so the live
app never sees a half-loaded table. Uses COPY, which loads 200k customers and
400k recommendation lists in a few minutes over the internet.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from fashionrec.dsn import clean_dsn
from fashionrec.serving.reasons import REASON_CODE

SCHEMA = Path(__file__).resolve().parent.parent / "db" / "schema.sql"


def copy_rows(cur, table: str, cols: list[str], rows, total: int):
    t = time.time()
    with cur.copy(f"COPY {table} ({', '.join(cols)}) FROM STDIN") as cp:
        for i, r in enumerate(rows):
            cp.write_row(r)
            if i and i % 500_000 == 0:
                print(f"    {table}: {i:,}/{total:,}")
    print(f"  {table}: {total:,} rows in {time.time() - t:.1f}s")


def vec(v: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.5f}" for x in v) + "]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--dsn", default=os.environ.get("DATABASE_URL"))
    a = ap.parse_args()
    a.dsn = clean_dsn(a.dsn)
    if not a.dsn:
        sys.exit("set DATABASE_URL or pass --dsn")
    art = Path(a.artifacts)
    if not (art / "customers.parquet").exists():
        sys.exit(f"no trained model in {art.resolve()}: run .\\fr train first (or check --artifacts)")

    cust = pd.read_parquet(art / "customers.parquet")
    hist = pd.read_parquet(art / "history.parquet").set_index("cidx")["items"]
    recs = pd.read_parquet(art / "recs.parquet")
    user_tt = np.load(art / "user_tt.npy")
    cid_of = pd.Series(cust["customer_id"].to_numpy(), index=cust["cidx"].to_numpy())
    recs["customer_id"] = cid_of.loc[recs["cidx"]].to_numpy()
    recs["code"] = recs["reason"].map(REASON_CODE).fillna(0).astype(int)
    recs = recs.sort_values(["customer_id", "model", "rank"])
    grouped = recs.groupby(["customer_id", "model"], sort=False)
    dim = user_tt.shape[1]

    with psycopg.connect(a.dsn) as conn, conn.cursor() as cur:
        # build fresh *_new tables from the schema file (so schema changes apply), swap at the end
        ddl = SCHEMA.read_text(encoding="utf-8").replace("vector(64)", f"vector({dim})")
        for t in ("customers", "recs", "user_vectors"):
            cur.execute(f"DROP TABLE IF EXISTS {t}_new")
            ddl = ddl.replace(f"CREATE TABLE IF NOT EXISTS {t} (", f"CREATE TABLE {t}_new (")
        cur.execute(ddl)

        copy_rows(cur, "customers_new",
                  ["customer_id", "cidx", "age", "age_bucket", "club_member_status", "n_tx", "history"],
                  ((r.customer_id, int(r.cidx), float(r.age), int(r.age_bucket), r.club_member_status, int(r.n_tx),
                    [int(x) for x in hist.get(r.cidx, [])]) for r in cust.itertuples()), len(cust))
        copy_rows(cur, "recs_new", ["customer_id", "model", "items", "scores", "reasons"],
                  ((cid, model, g["aidx"].astype(int).tolist(), g["score"].astype(float).tolist(),
                    g["code"].tolist()) for (cid, model), g in grouped), grouped.ngroups)
        copy_rows(cur, "user_vectors_new", ["customer_id", "embedding"],
                  ((c, vec(user_tt[row])) for c, row in zip(cust["customer_id"], cust["row"])), len(cust))

        t = time.time()
        cur.execute("SET maintenance_work_mem = '256MB'")
        cur.execute("CREATE INDEX ON user_vectors_new USING hnsw (embedding vector_ip_ops) "
                    "WITH (m = 16, ef_construction = 64)")
        print(f"  indexes built in {time.time() - t:.1f}s")

        for t in ("customers", "recs", "user_vectors"):
            cur.execute(f"DROP TABLE IF EXISTS {t}; ALTER TABLE {t}_new RENAME TO {t}")
            cur.execute("SELECT indexname FROM pg_indexes WHERE tablename = %s", (t,))
            for (name,) in cur.fetchall():
                if f"{t}_new" in name:
                    cur.execute(f'ALTER INDEX "{name}" RENAME TO "{name.replace(f"{t}_new", t)}"')
        cur.execute("INSERT INTO model_runs (artifacts, manifest, metrics) VALUES (%s, %s, %s)",
                    (str(art), (art / "manifest.json").read_text(encoding="utf-8"), json.dumps(
                        {k: v for k, v in json.loads((art / "metrics.json").read_text(encoding="utf-8")).items()
                         if k in ("rankers", "retrievers", "cold_start")})))
        conn.commit()
        cur.execute("SELECT pg_size_pretty(pg_database_size(current_database()))")
        print(f"done. database size now {cur.fetchone()[0]} (Neon free plan allows 0.5-1 GB per project)")


if __name__ == "__main__":
    main()
