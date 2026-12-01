"""Turn the raw H&M CSVs into compact, integer-indexed parquet tables.

Output (in cfg.data.work_dir):
  articles.parquet   one row per article, aidx = row number, encoded categoricals, text, image path
  customers.parquet  sampled active customers, cidx = row number, encoded features
  tx.parquet         transactions of sampled customers in the last N weeks
  meta.json          dates, sizes, categorical cardinalities

Time is stored as `days_back` (0 = last day in the data) and `week`
(0 = last 7 days, which is the test week).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config

ITEM_CATS = [
    "product_type_no", "product_group_name", "colour_group_code", "perceived_colour_master_id",
    "graphical_appearance_no", "section_no", "garment_group_no", "index_group_no", "department_no",
]
USER_CATS = ["age_bucket", "club_member_status", "fashion_news_frequency", "fn_active"]
AGE_BINS = [0, 20, 25, 30, 35, 40, 50, 60, 200]


def image_relpath(article_id: int) -> str:
    sid = f"{int(article_id):010d}"
    return f"{sid[:3]}/{sid}.jpg"


def _encode(series: pd.Series) -> tuple[pd.Series, list]:
    """Map values to 1..K, 0 reserved for unknown / unseen."""
    s = series.astype("string").fillna("__nan__")
    vocab = sorted(s.unique().tolist())
    mapping = {v: i + 1 for i, v in enumerate(vocab)}
    return s.map(mapping).astype("int32"), vocab


def build_item_text(a: pd.DataFrame) -> pd.Series:
    return (a["prod_name"].fillna("") + ". " + a["colour_group_name"].fillna("") + " "
            + a["product_type_name"].fillna("") + ", " + a["graphical_appearance_name"].fillna("").str.lower()
            + ". " + a["index_group_name"].fillna("") + ". " + a["detail_desc"].fillna("")).str.slice(0, 300)


def prepare(cfg: Config) -> dict:
    raw, work = Path(cfg.data.raw_dir), cfg.work
    work.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.data.seed)

    # ---------------- transactions: last N weeks ----------------
    tx = pd.read_csv(raw / "transactions_train.csv",
                     dtype={"customer_id": "string", "article_id": "int64", "price": "float32",
                            "sales_channel_id": "int8"}, parse_dates=["t_dat"], engine="c")
    max_date = tx["t_dat"].max()
    tx["days_back"] = (max_date - tx["t_dat"]).dt.days.astype("int16")
    tx = tx[tx["days_back"] < 7 * cfg.data.weeks_history].copy()
    tx["week"] = (tx["days_back"] // 7).astype("int8")
    print(f"transactions in window: {len(tx):,} ({tx['t_dat'].min().date()} .. {max_date.date()})")

    # ---------------- customers: sample active ones ----------------
    active = tx["customer_id"].unique()
    if cfg.data.max_customers and len(active) > cfg.data.max_customers:
        active = rng.choice(active, cfg.data.max_customers, replace=False)
    cust = pd.read_csv(raw / "customers.csv", dtype={"customer_id": "string"})
    cust = cust[cust["customer_id"].isin(set(active))].reset_index(drop=True)
    cust["cidx"] = np.arange(len(cust), dtype=np.int32)
    cust["age_bucket"] = pd.cut(cust["age"].fillna(-1), [-2] + AGE_BINS, labels=False).astype("int32")
    cust["fn_active"] = (cust["FN"].fillna(0).astype(int) * 2 + cust["Active"].fillna(0).astype(int))
    cust["fashion_news_frequency"] = cust["fashion_news_frequency"].replace({"None": "NONE"})
    user_vocab = {}
    for c in USER_CATS:
        cust[f"u_{c}"], user_vocab[c] = _encode(cust[c])
    cust["age"] = cust["age"].fillna(cust["age"].median()).astype("float32")

    # ---------------- articles ----------------
    art = pd.read_csv(raw / "articles.csv", dtype={"article_id": "int64"})
    art = art.sort_values("article_id").reset_index(drop=True)
    art["aidx"] = np.arange(len(art), dtype=np.int32)
    item_vocab = {}
    for c in ITEM_CATS:
        art[f"i_{c}"], item_vocab[c] = _encode(art[c])
    art["text"] = build_item_text(art)
    art["image_path"] = art["article_id"].map(image_relpath)
    art["has_image"] = [(raw / "images" / p).exists() for p in art["image_path"]]

    # ---------------- index transactions ----------------
    cmap = pd.Series(cust["cidx"].to_numpy(), index=cust["customer_id"])
    amap = pd.Series(art["aidx"].to_numpy(), index=art["article_id"])
    tx = tx[tx["customer_id"].isin(cmap.index)]
    tx = pd.DataFrame({
        "cidx": cmap.loc[tx["customer_id"]].to_numpy().astype("int32"),
        "aidx": amap.loc[tx["article_id"]].to_numpy().astype("int32"),
        "days_back": tx["days_back"].to_numpy(),
        "week": tx["week"].to_numpy(),
        "price": tx["price"].to_numpy(),
        "channel": tx["sales_channel_id"].to_numpy(),
    })

    keep_art = ["aidx", "article_id", "product_code", "prod_name", "product_type_name", "product_group_name",
                "colour_group_name", "graphical_appearance_name", "index_group_name", "section_name",
                "garment_group_name", "department_name", "detail_desc", "text", "image_path", "has_image"] \
        + [f"i_{c}" for c in ITEM_CATS]
    keep_cust = ["cidx", "customer_id", "age", "age_bucket", "club_member_status", "fashion_news_frequency"] \
        + [f"u_{c}" for c in USER_CATS]
    art[keep_art].to_parquet(work / "articles.parquet", index=False)
    cust[keep_cust].to_parquet(work / "customers.parquet", index=False)
    tx.to_parquet(work / "tx.parquet", index=False)

    meta = {
        "max_date": str(max_date.date()),
        "n_users": len(cust), "n_items": len(art), "n_tx": len(tx),
        "weeks": int(cfg.data.weeks_history),
        "item_cards": {c: len(v) + 1 for c, v in item_vocab.items()},
        "user_cards": {c: len(v) + 1 for c, v in user_vocab.items()},
        "user_vocab": {c: [str(x) for x in v] for c, v in user_vocab.items()},
    }
    (work / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"prepared: {meta['n_users']:,} customers, {meta['n_items']:,} articles, {meta['n_tx']:,} transactions")
    return meta
