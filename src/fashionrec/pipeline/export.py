"""Write everything the API needs into cfg.artifacts_dir.

  manifest.json      what produced these files
  metrics.json       offline evaluation report (shown in the app's Model report tab)
  items.parquet      catalogue for display
  img_emb.npy        CLIP image vectors   (shop by photo, text search, similar items)
  txt_emb.npy        CLIP text vectors
  item_tt.npy        two-tower article vectors (new-shopper recs, targeting)
  user_tt.npy        two-tower customer vectors (targeting)
  customers.parquet  served customers with display fields
  history.parquet    last purchases per customer
  recs.parquet       top-12 per customer from each ranker, with the reason shown in the UI
  popular.npy        trending fallback
  user_tower.onnx    user tower for shoppers with no account (runs in the API)
"""
from __future__ import annotations

import json
import time
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from ..config import Config
from ..models.candidates import build_features, compute_stats, generate_candidates
from ..models.common import Data, Fold, build_histories
from ..serving.reasons import REASON_LABELS

REASONS = [
    ("src_repurchase", "Bought before"),
    ("ui_same_product", "New colour of a favourite"),
    ("src_two_tower", "Matches your style"),
    ("src_lightgcn", "Shoppers like you bought this"),
    ("src_als", "Often bought by similar customers"),
    ("src_popular", "Trending this week"),
]


def _reason(df: pd.DataFrame) -> np.ndarray:
    out = np.full(len(df), REASON_LABELS[0], dtype=object)
    for col, text in reversed(REASONS):
        if col in df:
            out[(df[col].to_numpy() > 0)] = text
    return out


def export_artifacts(cfg: Config, data: Data, fold: Fold, ret: dict, rankers: dict, report: dict) -> None:
    out = cfg.artifacts
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.data.seed)

    users = np.arange(data.n_users)
    if cfg.serve_customers and data.n_users > cfg.serve_customers:
        users = np.sort(rng.choice(users, cfg.serve_customers, replace=False))

    # ---------------- recommendations in chunks ----------------
    stats = compute_stats(fold, data)
    rec_parts = []
    t = time.time()
    for s in range(0, len(users), 20_000):
        chunk = users[s:s + 20_000]
        cands = generate_candidates(fold, chunk, ret, ret["popular"], ret["repurchase"], cfg.ranker)
        feats = build_features(cands, fold, data, ret, ret["popular"], ret["repurchase"], stats)
        reason = _reason(feats)
        for name, model in rankers.items():
            d = pd.DataFrame({"cidx": feats["cidx"].to_numpy(), "aidx": feats["aidx"].to_numpy(),
                              "score": model.predict(feats).astype("float32"), "reason": reason})
            d = d.sort_values(["cidx", "score"], ascending=[True, False])
            d["rank"] = d.groupby("cidx").cumcount().astype("int16")
            d = d[d["rank"] < 12]
            d["model"] = name
            rec_parts.append(d)
        print(f"  scored {min(s + 20_000, len(users)):,}/{len(users):,} customers ({time.time() - t:.0f}s)")
    recs = pd.concat(rec_parts, ignore_index=True)
    recs.to_parquet(out / "recs.parquet", index=False)

    # ---------------- vectors ----------------
    tt = ret["two_tower"]
    np.save(out / "item_tt.npy", tt.V.astype(np.float32))
    np.save(out / "user_tt.npy", tt.U[users].astype(np.float32))
    np.save(out / "img_emb.npy", data.img_emb.astype(np.float16))
    np.save(out / "txt_emb.npy", data.txt_emb.astype(np.float16))
    np.save(out / "popular.npy", ret["popular"].order[:200].astype(np.int32))
    tt.export_user_tower_onnx(str(out / "user_tower.onnx"))

    # ---------------- catalogue ----------------
    art = data.articles
    f = fold.fit
    sales4 = f[f["week"] <= 3].groupby("aidx").size().reindex(range(data.n_items)).fillna(0)
    first_day = f.groupby("aidx")["days_back"].max().reindex(range(data.n_items))
    items = art[["aidx", "article_id", "prod_name", "product_type_name", "product_group_name",
                 "colour_group_name", "graphical_appearance_name", "index_group_name", "section_name",
                 "garment_group_name", "detail_desc", "image_path", "has_image"]].copy()
    items["price"] = f.groupby("aidx")["price"].mean().reindex(range(data.n_items)).fillna(0).to_numpy()
    items["sales_4w"] = sales4.to_numpy().astype("int32")
    items["is_new"] = (first_day.to_numpy() <= 6)          # first sale in the last 7 days
    items["on_sale"] = items["aidx"].isin(set(fold.active_items().tolist()))
    items.to_parquet(out / "items.parquet", index=False)

    # ---------------- customers + history ----------------
    cust = data.customers.iloc[users].copy()
    cust["row"] = np.arange(len(users), dtype=np.int32)           # row in user_tt.npy
    cust["n_tx"] = f.groupby("cidx").size().reindex(users).fillna(0).astype("int32").to_numpy()
    cust.to_parquet(out / "customers.parquet", index=False)
    hist = build_histories(f, users, 20)
    pd.DataFrame({"cidx": users, "items": [h[h >= 0].tolist() for h in hist]}).to_parquet(
        out / "history.parquet", index=False)

    manifest = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "encoder": cfg.encoder.kind, "clip_model": cfg.encoder.clip_model,
        "clip_pretrained": cfg.encoder.clip_pretrained, "tt_dim": int(tt.V.shape[1]),
        "content_dim": int(data.img_emb.shape[1]), "n_items": int(data.n_items),
        "n_customers_served": len(users), "data_max_date": data.meta["max_date"],
        "rankers": list(rankers), "user_cards": data.meta["user_cards"], "user_vocab": data.meta["user_vocab"],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print(f"  artifacts written to {out}")
