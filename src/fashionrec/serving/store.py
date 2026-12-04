"""Data access for the API.

LocalStore  reads everything from the artifacts folder (local dev, tests).
PgStore     keeps the catalogue and article vectors in memory (small, read-heavy),
            and reads customers, recommendations and customer vectors from
            Postgres + pgvector (Neon), where an HNSW index serves targeting.

Both expose the same methods, so the API code does not care which is used.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..dsn import database_url
from .artifacts import large_file
from .reasons import REASON_LABELS


def _l2(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def _unit_rows(x: np.ndarray) -> np.ndarray:
    """float32 copy with unit-length rows, normalised in place: no extra full-size temporary (105k x 512 = 215 MB)."""
    x = x.astype(np.float32, copy=False)
    x /= np.maximum(np.sqrt(np.einsum("ij,ij->i", x, x)), 1e-8)[:, None]
    return x


def ab_variant(customer_id: str, models: list[str]) -> str:
    """Stable 50/50 split of customers between rankers for the online A/B test."""
    h = int(hashlib.sha1(customer_id.encode()).hexdigest(), 16)
    return models[h % len(models)]


class LocalStore:
    def __init__(self, artifacts: Path):
        a = Path(artifacts)
        self.dir = a
        self.manifest = json.loads((a / "manifest.json").read_text(encoding="utf-8"))
        self.metrics = json.loads((a / "metrics.json").read_text(encoding="utf-8"))
        self.items = pd.read_parquet(a / "items.parquet").set_index("aidx", drop=False)
        self.aidx_of = pd.Series(self.items["aidx"].to_numpy(), index=self.items["article_id"].to_numpy())
        with large_file(a, "img_emb.npy") as p:
            self.img = _unit_rows(np.load(p))
        with large_file(a, "txt_emb.npy") as p:
            self.txt = _unit_rows(np.load(p))
        with large_file(a, "item_tt.npy") as p:
            self.item_tt = np.load(p).astype(np.float32, copy=False)
        self.popular = np.load(a / "popular.npy")
        self.on_sale = np.flatnonzero(self.items["on_sale"].to_numpy())
        # What search, similar items and new-shopper picks show: on sale AND with a photo. A product without a photo
        # (about 400 in H&M) has its text vector standing in for the photo one, and text-to-text matches score far
        # higher than text-to-photo ones, so those products used to fill the top of every text search.
        on_sale = self.items["on_sale"].to_numpy(bool)
        with_photo = on_sale & self.items["has_image"].to_numpy(bool)
        self.shown = np.flatnonzero(with_photo) if with_photo.any() else self.on_sale
        self.product_code = self.items["article_id"].to_numpy() // 1000
        self.models = self.manifest["rankers"]
        self._user_tower = None
        self._load_customers()

    # ------------------------------------------------------------ customers (overridden by PgStore)
    def _load_customers(self):
        a = self.dir
        self.customers = pd.read_parquet(a / "customers.parquet").set_index("customer_id", drop=False)
        self.user_tt = np.load(a / "user_tt.npy").astype(np.float32)
        h = pd.read_parquet(a / "history.parquet")
        self.history = dict(zip(h["cidx"].to_numpy().tolist(), h["items"].tolist()))
        r = pd.read_parquet(a / "recs.parquet")
        self.recs = {k: g for k, g in r.groupby(["cidx", "model"])}

    def sample_customers(self, n: int = 12, seed: int | None = None) -> list[dict]:
        c = self.customers[self.customers["n_tx"] >= 3]
        c = c.sample(min(n, len(c)), random_state=seed)
        return [self._cust_dict(r) for r in c.to_dict("records")]

    def _cust_dict(self, r: dict) -> dict:
        return {"customer_id": r["customer_id"], "age": int(r["age"]), "club_member_status": r["club_member_status"],
                "n_purchases": int(r["n_tx"])}

    def customer(self, customer_id: str) -> dict | None:
        if customer_id not in self.customers.index:
            return None
        r = self.customers.loc[customer_id].to_dict()
        d = self._cust_dict(r)
        d["history"] = self.item_cards(self.history.get(int(r["cidx"]), [])[:12])
        return d

    def recommend(self, customer_id: str, model: str) -> list[dict] | None:
        if customer_id not in self.customers.index:
            return None
        cidx = int(self.customers.loc[customer_id, "cidx"])
        g = self.recs.get((cidx, model))
        if g is None:
            return []
        return self.item_cards(g["aidx"].tolist(), extra={"reason": g["reason"].tolist(),
                                                           "score": g["score"].round(4).tolist()})

    def top_customers(self, vec: np.ndarray, k: int, exclude_buyers_of: int | None = None) -> pd.DataFrame:
        s = (self.user_tt @ vec).astype(np.float32)
        if exclude_buyers_of is not None:     # a campaign shouldn't go to people who already bought the product
            by_row = self.customers.set_index("row")["cidx"]
            bought = [r for r, c in by_row.items() if exclude_buyers_of in self.history.get(int(c), [])]
            s[bought] = -np.inf
        k = min(k, int(np.isfinite(s).sum()))
        top = np.argpartition(-s, k - 1)[:k] if k else np.array([], int)
        top = top[np.argsort(-s[top])]
        rows = self.customers.set_index("row").loc[top]
        return pd.DataFrame({"customer_id": rows["customer_id"].to_numpy(), "age": rows["age"].to_numpy().astype(int),
                             "club_member_status": rows["club_member_status"].to_numpy(),
                             "n_purchases": rows["n_tx"].to_numpy(), "score": s[top].round(4).astype(float)})

    def customer_stats(self) -> pd.DataFrame:
        return self.customers[["age"]]

    # ------------------------------------------------------------ catalogue
    def article(self, article_id: int) -> int | None:
        return int(self.aidx_of[article_id]) if article_id in self.aidx_of.index else None

    def item_cards(self, aidx: list[int], extra: dict | None = None) -> list[dict]:
        aidx = [int(a) for a in aidx]
        if not aidx:
            return []
        rows = self.items.loc[aidx]
        out = []
        for j, r in enumerate(rows.to_dict("records")):
            d = {"article_id": int(r["article_id"]), "name": r["prod_name"], "type": r["product_type_name"],
                 "colour": r["colour_group_name"], "department": r["index_group_name"],
                 "section": r["section_name"], "description": r["detail_desc"], "image": r["image_path"],
                 "has_image": bool(r["has_image"]), "price": round(float(r["price"]), 4),
                 "is_new": bool(r["is_new"]), "sales_4w": int(r["sales_4w"])}
            for k, v in (extra or {}).items():
                d[k] = v[j]
            out.append(d)
        return out

    def _nearest(self, scores: np.ndarray, k: int, pool: np.ndarray | None = None, exclude=()) -> list[int]:
        scores = scores.astype(np.float32, copy=True)
        if pool is not None:
            masked = np.full_like(scores, -np.inf)
            masked[pool] = scores[pool]
            scores = masked
        for e in exclude:
            scores[e] = -np.inf
        k = min(k, int(np.isfinite(scores).sum()))     # never pad with items that were filtered out
        if k <= 0:
            return []
        top = np.argpartition(-scores, k - 1)[:k]
        return top[np.argsort(-scores[top])].tolist()

    def similar(self, aidx: int, k: int = 12) -> list[dict]:
        """Similar-looking products that are still on sale, leaving out other colours of the same product."""
        s = self.img @ self.img[aidx] + 0.5 * (self.txt @ self.txt[aidx])
        same = np.flatnonzero(self.product_code == self.product_code[aidx])     # other colours of itself
        idx = self._nearest(s, k, pool=self.shown, exclude=same)
        return self.item_cards(idx, extra={"score": [round(float(s[i]), 3) for i in idx]})

    def search_vec(self, q: np.ndarray, k: int = 24, text_weight: float = 0.5) -> list[dict]:
        """Text or photo search over products that are still on sale."""
        s = self.img @ q + text_weight * (self.txt @ q)
        idx = self._nearest(s, k, pool=self.shown)
        return self.item_cards(idx, extra={"score": [round(float(s[i]), 3) for i in idx]})

    def new_arrivals(self, k: int = 48) -> list[dict]:
        new = self.items[self.items["is_new"]].sort_values("sales_4w", ascending=False)
        return self.item_cards(new["aidx"].head(k).tolist())

    def browse(self, k: int = 60) -> list[dict]:
        return self.item_cards(self.popular[:k].tolist())

    # ------------------------------------------------------------ new shopper (no account)
    def user_tower(self):
        if self._user_tower is None:
            import onnxruntime as ort
            self._user_tower = ort.InferenceSession(str(self.dir / "user_tower.onnx"),
                                                    providers=["CPUExecutionProvider"])
        return self._user_tower

    def new_shopper(self, liked: list[int], k: int = 24, age_bucket: int = 0) -> list[dict]:
        if liked:
            mean = self.item_tt[liked].mean(0, keepdims=True)
        else:
            mean = np.zeros((1, self.item_tt.shape[1]), np.float32)
        g = len(self.manifest["user_cards"])
        ucats = np.zeros((1, g), np.int64)
        ucats[0, 0] = age_bucket
        vec = self.user_tower().run(None, {"hist_mean": mean.astype(np.float32),
                                           "hist_len": np.array([len(liked)], np.float32), "ucats": ucats})[0][0]
        s = self.item_tt @ vec
        idx = self._nearest(s, k, pool=self.shown, exclude=liked)
        return self.item_cards(idx, extra={"score": [round(float(s[i]), 3) for i in idx]})

    # ------------------------------------------------------------ targeting
    def targeting(self, aidx: int, k: int = 200) -> dict:
        top = self.top_customers(self.item_tt[aidx], k, exclude_buyers_of=aidx)
        bins = [0, 20, 25, 30, 35, 40, 50, 60, 200]
        labels = ["<20", "20-24", "25-29", "30-34", "35-39", "40-49", "50-59", "60+"]
        dist = pd.cut(top["age"], bins, right=False, labels=labels).value_counts().reindex(labels).fillna(0)
        base = pd.cut(self.customer_stats()["age"], bins, right=False, labels=labels).value_counts(normalize=True) \
            .reindex(labels).fillna(0)
        return {
            "article": self.item_cards([aidx])[0],
            "customers": top.round({"score": 4}).to_dict("records"),
            "age_mix": [{"bucket": b, "share": round(float(dist[b]) / max(len(top), 1), 3),
                         "base": round(float(base[b]), 3)} for b in labels],
            "club_active_share": round(float((top["club_member_status"] == "ACTIVE").mean()), 3) if len(top) else 0.0,
            "mean_score": round(float(top["score"].mean()), 4) if len(top) else 0.0,
        }


class PgStore(LocalStore):
    """Customers, recommendations and customer vectors come from Postgres (Neon)."""

    def __init__(self, artifacts: Path, dsn: str):
        self.dsn = dsn
        self._local = threading.local()
        super().__init__(artifacts)

    def _load_customers(self):
        pass

    def _conn(self):
        import psycopg
        c = getattr(self._local, "conn", None)
        if c is None or c.closed:
            c = psycopg.connect(self.dsn, autocommit=True)
            self._local.conn = c
        return c

    def _q(self, sql: str, params=()):
        for attempt in range(2):          # Neon scales to zero; the first query after idle may need a retry
            try:
                with self._conn().cursor() as cur:
                    cur.execute(sql, params)
                    return cur.fetchall() if cur.description else []
            except Exception:
                self._local.conn = None
                if attempt:
                    raise
                time.sleep(1)

    def sample_customers(self, n: int = 12, seed: int | None = None) -> list[dict]:
        rows = self._q("SELECT customer_id, age, club_member_status, n_tx FROM customers "
                       "TABLESAMPLE SYSTEM (1) WHERE n_tx >= 3 LIMIT %s", (n,))
        if len(rows) < n:
            rows = self._q("SELECT customer_id, age, club_member_status, n_tx FROM customers "
                           "WHERE n_tx >= 3 ORDER BY random() LIMIT %s", (n,))
        return [{"customer_id": r[0], "age": int(r[1]), "club_member_status": r[2], "n_purchases": int(r[3])}
                for r in rows]

    def customer(self, customer_id: str) -> dict | None:
        rows = self._q("SELECT customer_id, age, club_member_status, n_tx, history FROM customers "
                       "WHERE customer_id = %s", (customer_id,))
        if not rows:
            return None
        r = rows[0]
        return {"customer_id": r[0], "age": int(r[1]), "club_member_status": r[2], "n_purchases": int(r[3]),
                "history": self.item_cards(list(r[4] or [])[:12])}

    def recommend(self, customer_id: str, model: str) -> list[dict] | None:
        rows = self._q("SELECT items, scores, reasons FROM recs WHERE customer_id = %s AND model = %s",
                       (customer_id, model))
        if not rows:
            exists = self._q("SELECT 1 FROM customers WHERE customer_id = %s", (customer_id,))
            return [] if exists else None
        items, scores, reasons = rows[0]
        return self.item_cards(items, extra={"score": [round(x, 4) for x in scores],
                                             "reason": [REASON_LABELS[c] for c in reasons]})

    def top_customers(self, vec: np.ndarray, k: int, exclude_buyers_of: int | None = None) -> pd.DataFrame:
        v = "[" + ",".join(f"{x:.6f}" for x in vec) + "]"
        # Take the nearest 2k + 100 through the vector index, then drop people who already bought the product.
        rows = self._q("SELECT * FROM (SELECT c.customer_id, c.age, c.club_member_status, c.n_tx, "
                       "-(u.embedding <#> %s::vector) AS score, c.history "
                       "FROM user_vectors u JOIN customers c USING (customer_id) "
                       "ORDER BY u.embedding <#> %s::vector LIMIT %s) t "
                       "WHERE %s::int IS NULL OR NOT (%s::int = ANY(COALESCE(t.history, '{}'))) "
                       "ORDER BY score DESC LIMIT %s",
                       (v, v, 2 * k + 100, exclude_buyers_of, exclude_buyers_of, k))
        rows = [r[:5] for r in rows]
        df = pd.DataFrame(rows, columns=["customer_id", "age", "club_member_status", "n_purchases", "score"])
        return df.astype({"age": int, "score": float}).round({"score": 4})

    def customer_stats(self) -> pd.DataFrame:
        if not hasattr(self, "_ages"):
            self._ages = pd.DataFrame(self._q("SELECT age FROM customers TABLESAMPLE SYSTEM (5)"), columns=["age"])
        return self._ages


# ---------------------------------------------------------------- event log (feedback loop)
class EventLog:
    """Impressions and clicks per ranker. Postgres when available, else a local SQLite file."""

    def __init__(self, dsn: str | None = None, path: str = "events.sqlite"):
        self.dsn = dsn
        if not dsn:
            self.db = sqlite3.connect(path, check_same_thread=False)
            self.db.execute("CREATE TABLE IF NOT EXISTS events (ts REAL, customer_id TEXT, article_id INTEGER, "
                            "event TEXT, model TEXT, surface TEXT)")
            self.lock = threading.Lock()

    def log(self, customer_id: str | None, article_ids: list[int], event: str, model: str | None, surface: str):
        rows = [(time.time(), customer_id, int(a), event, model, surface) for a in article_ids]
        if self.dsn:
            import psycopg
            with psycopg.connect(self.dsn, autocommit=True) as c, c.cursor() as cur:
                cur.executemany("INSERT INTO events (ts, customer_id, article_id, event, model, surface) "
                                "VALUES (to_timestamp(%s), %s, %s, %s, %s, %s)", rows)
        else:
            with self.lock:
                self.db.executemany("INSERT INTO events VALUES (?,?,?,?,?,?)", rows)
                self.db.commit()

    def ctr_by_model(self) -> list[dict]:
        sql = ("SELECT model, SUM(CASE WHEN event='impression' THEN 1 ELSE 0 END), "
               "SUM(CASE WHEN event='click' THEN 1 ELSE 0 END) FROM events WHERE surface='for_you' "
               "AND model IS NOT NULL GROUP BY model ORDER BY model")
        if self.dsn:
            import psycopg
            with psycopg.connect(self.dsn) as c, c.cursor() as cur:
                cur.execute(sql)
                rows = cur.fetchall()
        else:
            with self.lock:
                rows = self.db.execute(sql).fetchall()
        return [{"model": m, "impressions": int(i), "clicks": int(c), "ctr": round(c / i, 4) if i else 0.0}
                for m, i, c in rows]


def open_store(artifacts: Path) -> LocalStore:
    dsn = database_url()
    return PgStore(artifacts, dsn) if dsn else LocalStore(artifacts)
