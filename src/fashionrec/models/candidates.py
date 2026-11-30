"""Stage 1 -> stage 2 glue: merge retriever candidates and build ranking features.

Every candidate (customer, article) pair gets the score from *every* retriever,
not just the one that proposed it, plus customer, article and customer x article
statistics computed only from data before the label week (no leakage).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import RankerConfig
from .common import Data, Fold, build_histories

RETRIEVER_NAMES = ["als", "lightgcn", "two_tower"]

CAT_FEATURES = ["i_product_type_no", "i_colour_group_code", "i_section_no", "i_garment_group_no",
                "i_index_group_no", "i_graphical_appearance_no", "u_age_bucket", "u_club_member_status"]
DENSE_FEATURES = [
    # retriever scores and ranks
    "als_score", "als_rank", "lightgcn_score", "lightgcn_rank", "two_tower_score", "two_tower_rank",
    "repurchase_score", "pop_score", "n_sources",
    # article
    "item_sales_1w", "item_sales_4w", "item_buyers_4w", "item_mean_price", "item_days_since_first",
    "item_days_since_last", "item_trend",
    # customer
    "user_n_tx", "user_n_items", "user_days_since_last", "user_mean_price", "user_online_share", "age",
    # customer x article
    "ui_count", "ui_days_since", "ui_same_product", "ui_type_share", "ui_colour_share", "ui_price_ratio",
    "ui_img_sim", "ui_txt_sim",
]
FEATURES = DENSE_FEATURES + CAT_FEATURES


def generate_candidates(fold: Fold, users: np.ndarray, retrievers: dict, pop, rep, rcfg: RankerConfig) -> pd.DataFrame:
    parts = []
    for name in RETRIEVER_NAMES:
        r = retrievers[name]
        idx, _ = r.recommend(users, rcfg.k_per_source)
        parts.append(pd.DataFrame({"cidx": np.repeat(users, idx.shape[1]), "aidx": idx.ravel(),
                                   f"src_{name}": 1}))
    idx, _ = pop.recommend(users, rcfg.k_popular)
    parts.append(pd.DataFrame({"cidx": np.repeat(users, idx.shape[1]), "aidx": idx.ravel(), "src_popular": 1}))
    rc = rep.candidates(users, rcfg.k_repurchase)
    parts.append(pd.DataFrame({"cidx": rc["cidx"].to_numpy(), "aidx": rc["aidx"].to_numpy(), "src_repurchase": 1}))
    c = pd.concat(parts, ignore_index=True)
    src_cols = [col for col in c.columns if col.startswith("src_")]
    c = c.fillna(0).groupby(["cidx", "aidx"], as_index=False)[src_cols].max()
    for col in src_cols:
        c[col] = c[col].astype("int8")
    c["n_sources"] = c[src_cols].sum(axis=1).astype("int8")
    return c


def _stats(fold: Fold, data: Data) -> dict:
    f, L = fold.fit, fold.label_week
    ref = fold.ref_day
    art = data.articles
    item = pd.DataFrame(index=np.arange(data.n_items))
    g = f.groupby("aidx")
    item["item_sales_1w"] = f[f["week"] == L + 1].groupby("aidx").size()
    item["item_sales_4w"] = f[f["week"] <= L + 4].groupby("aidx").size()
    item["item_buyers_4w"] = f[f["week"] <= L + 4].groupby("aidx")["cidx"].nunique()
    item["item_mean_price"] = g["price"].mean()
    item["item_days_since_first"] = g["days_back"].max() - ref
    item["item_days_since_last"] = g["days_back"].min() - ref
    prev = f[f["week"] == L + 2].groupby("aidx").size()
    item = item.fillna({"item_sales_1w": 0, "item_sales_4w": 0, "item_buyers_4w": 0})
    item["item_trend"] = (item["item_sales_1w"] + 1) / (prev.reindex(item.index).fillna(0) + 1)
    item["item_days_since_first"] = item["item_days_since_first"].fillna(-1)
    item["item_days_since_last"] = item["item_days_since_last"].fillna(999)

    gu = f.groupby("cidx")
    user = pd.DataFrame(index=np.arange(data.n_users))
    user["user_n_tx"] = gu.size()
    user["user_n_items"] = gu["aidx"].nunique()
    user["user_days_since_last"] = gu["days_back"].min() - ref
    user["user_mean_price"] = gu["price"].mean()
    user["user_online_share"] = (f["channel"] == 2).groupby(f["cidx"]).mean()
    user = user.fillna({"user_n_tx": 0, "user_n_items": 0, "user_days_since_last": 999})

    fa = f[["cidx", "aidx", "days_back"]].copy()
    fa["product_code"] = art["product_code"].to_numpy()[fa["aidx"]]
    fa["ptype"] = art["i_product_type_no"].to_numpy()[fa["aidx"]]
    fa["colour"] = art["i_colour_group_code"].to_numpy()[fa["aidx"]]
    ui = fa.groupby(["cidx", "aidx"]).agg(ui_count=("days_back", "size"), ui_last=("days_back", "min"))
    up = fa.groupby(["cidx", "product_code"]).size().rename("ui_same_product")
    ut = (fa.groupby(["cidx", "ptype"]).size() / fa.groupby("cidx").size()).rename("ui_type_share")
    uc = (fa.groupby(["cidx", "colour"]).size() / fa.groupby("cidx").size()).rename("ui_colour_share")
    return dict(item=item, user=user, ui=ui, up=up, ut=ut, uc=uc)


def _content_profile(fold: Fold, data: Data, users: np.ndarray, emb: np.ndarray, n: int = 10) -> np.ndarray:
    hist = build_histories(fold.fit, users, n)
    mask = hist >= 0
    v = emb[np.maximum(hist, 0)] * mask[..., None]
    v = v.sum(axis=1) / np.maximum(mask.sum(1, keepdims=True), 1)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)


def build_features(cands: pd.DataFrame, fold: Fold, data: Data, retrievers: dict, pop, rep,
                   stats: dict | None = None) -> pd.DataFrame:
    stats = stats or _stats(fold, data)
    df = cands.copy()
    u, i = df["cidx"].to_numpy(), df["aidx"].to_numpy()
    for name in RETRIEVER_NAMES:
        df[f"{name}_score"] = retrievers[name].score(u, i)
        df[f"{name}_rank"] = df.groupby("cidx")[f"{name}_score"].rank(ascending=False, method="first").astype("float32")
    df["repurchase_score"] = rep.score(u, i)
    df["pop_score"] = pop.score(u, i)

    item, user = stats["item"], stats["user"]
    for c in item.columns:
        df[c] = item[c].to_numpy()[i].astype("float32")
    for c in user.columns:
        df[c] = user[c].to_numpy()[u].astype("float32")
    df["age"] = data.customers["age"].to_numpy()[u]

    key = pd.MultiIndex.from_arrays([u, i])
    ui = stats["ui"].reindex(key)
    df["ui_count"] = ui["ui_count"].fillna(0).to_numpy(np.float32)
    df["ui_days_since"] = (ui["ui_last"] - fold.ref_day).fillna(999).to_numpy(np.float32)
    art = data.articles
    df["ui_same_product"] = stats["up"].reindex(pd.MultiIndex.from_arrays(
        [u, art["product_code"].to_numpy()[i]])).fillna(0).to_numpy(np.float32)
    df["ui_type_share"] = stats["ut"].reindex(pd.MultiIndex.from_arrays(
        [u, art["i_product_type_no"].to_numpy()[i]])).fillna(0).to_numpy(np.float32)
    df["ui_colour_share"] = stats["uc"].reindex(pd.MultiIndex.from_arrays(
        [u, art["i_colour_group_code"].to_numpy()[i]])).fillna(0).to_numpy(np.float32)
    df["ui_price_ratio"] = (df["item_mean_price"] / df["user_mean_price"]).fillna(1.0).astype("float32")

    users = np.unique(u)
    row = pd.Series(np.arange(len(users)), index=users).loc[u].to_numpy()
    for emb_name, emb in (("img", data.img_emb), ("txt", data.txt_emb)):
        prof = _content_profile(fold, data, users, emb)
        sim = np.empty(len(df), np.float32)
        for s in range(0, len(df), 200_000):      # chunked: 512-d gathers for millions of rows would not fit in RAM
            sim[s:s + 200_000] = np.einsum("ij,ij->i", prof[row[s:s + 200_000]], emb[i[s:s + 200_000]])
        df[f"ui_{emb_name}_sim"] = sim

    for c in [x for x in CAT_FEATURES if x.startswith("i_")]:
        df[c] = art[c].to_numpy()[i]
    for c in [x for x in CAT_FEATURES if x.startswith("u_")]:
        df[c] = data.customers[c].to_numpy()[u]

    if fold.labels is not None:
        lab = pd.MultiIndex.from_frame(fold.labels[["cidx", "aidx"]])
        df["label"] = key.isin(lab).astype("int8")
    df[DENSE_FEATURES] = df[DENSE_FEATURES].astype("float32").fillna(0)
    return df


def compute_stats(fold: Fold, data: Data) -> dict:
    return _stats(fold, data)
