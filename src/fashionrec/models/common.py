"""Shared structures for all models: data folds, histories, fast top-k."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch

from ..config import Config
from ..data.prepare import ITEM_CATS, USER_CATS


@dataclass
class Data:
    """Everything loaded once from work_dir."""
    articles: pd.DataFrame
    customers: pd.DataFrame
    tx: pd.DataFrame
    img_emb: np.ndarray
    txt_emb: np.ndarray
    meta: dict

    @property
    def n_users(self) -> int:
        return len(self.customers)

    @property
    def n_items(self) -> int:
        return len(self.articles)

    @property
    def item_cats(self) -> np.ndarray:
        return self.articles[[f"i_{c}" for c in ITEM_CATS]].to_numpy(np.int64)

    @property
    def user_cats(self) -> np.ndarray:
        return self.customers[[f"u_{c}" for c in USER_CATS]].to_numpy(np.int64)

    @staticmethod
    def load(cfg: Config) -> Data:
        w = cfg.work
        return Data(
            articles=pd.read_parquet(w / "articles.parquet"),
            customers=pd.read_parquet(w / "customers.parquet"),
            tx=pd.read_parquet(w / "tx.parquet"),
            img_emb=np.load(w / "img_emb.npy").astype(np.float32),
            txt_emb=np.load(w / "txt_emb.npy").astype(np.float32),
            meta=json.loads((w / "meta.json").read_text(encoding="utf-8")),
        )


@dataclass
class Fold:
    """Train on weeks strictly older than `label_week`, predict `label_week`.

    label_week = 1  -> ranker training fold (labels = second to last week)
    label_week = 0  -> test fold (labels = last week, the official H&M setup)
    label_week = -1 -> production fold (fit on everything, no labels)
    """
    name: str
    label_week: int
    fit: pd.DataFrame
    labels: pd.DataFrame | None
    extra: dict = field(default_factory=dict)

    @property
    def ref_day(self) -> int:
        """days_back of the newest day inside the fit window (age 0 for time decay)."""
        return 7 * (self.label_week + 1)

    def actual(self, users: np.ndarray | None = None) -> dict[int, set]:
        if self.labels is None:
            return {}
        lab = self.labels
        if users is not None:
            lab = lab[lab["cidx"].isin(set(users.tolist()))]
        return lab.groupby("cidx")["aidx"].apply(set).to_dict()

    def active_items(self, weeks: int = 4) -> np.ndarray:
        """Items sold in the last `weeks` weeks of the fit window (the catalogue still on sale)."""
        recent = self.fit[self.fit["week"] <= self.label_week + weeks]
        return np.unique(recent["aidx"].to_numpy())


def make_fold(data: Data, name: str, label_week: int) -> Fold:
    tx = data.tx
    fit = tx[tx["week"] > label_week].reset_index(drop=True)
    labels = tx[tx["week"] == label_week][["cidx", "aidx"]].drop_duplicates() if label_week >= 0 else None
    return Fold(name, label_week, fit, labels)


def decay_weights(days_back: np.ndarray, ref_day: int, half_life_days: float) -> np.ndarray:
    age = np.maximum(days_back - ref_day, 0)
    return np.power(0.5, age / half_life_days).astype(np.float32)


def build_histories(fit: pd.DataFrame, users: np.ndarray, length: int) -> np.ndarray:
    """Most recent `length` distinct items per user (padded with -1), newest first."""
    h = fit[fit["cidx"].isin(set(users.tolist()))][["cidx", "aidx", "days_back"]]
    h = h.sort_values(["cidx", "days_back"]).drop_duplicates(["cidx", "aidx"])
    h = h[h.groupby("cidx").cumcount() < length]
    pos = h.groupby("cidx").cumcount().to_numpy()
    row_of = pd.Series(np.arange(len(users)), index=users)
    out = np.full((len(users), length), -1, dtype=np.int64)
    out[row_of.loc[h["cidx"]].to_numpy(), pos] = h["aidx"].to_numpy()
    return out


def topk_dot(user_vecs: np.ndarray, item_vecs: np.ndarray, k: int, allowed: np.ndarray | None = None,
             device: str = "cpu", chunk: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """Exact maximum inner product search over `allowed` items. Returns (item idx, scores)."""
    items = np.arange(len(item_vecs)) if allowed is None else np.asarray(allowed)
    V = torch.as_tensor(item_vecs[items], dtype=torch.float32, device=device)
    k = min(k, len(items))
    out_i, out_s = [], []
    for s in range(0, len(user_vecs), chunk):
        U = torch.as_tensor(user_vecs[s:s + chunk], dtype=torch.float32, device=device)
        sc, ix = torch.topk(U @ V.T, k, dim=1)
        out_i.append(items[ix.cpu().numpy()])
        out_s.append(sc.cpu().numpy())
    if not out_i:
        return np.zeros((0, k), np.int64), np.zeros((0, k), np.float32)
    return np.concatenate(out_i), np.concatenate(out_s)


def pair_dot(user_vecs: np.ndarray, item_vecs: np.ndarray, u: np.ndarray, i: np.ndarray) -> np.ndarray:
    out = np.empty(len(u), np.float32)
    for s in range(0, len(u), 1_000_000):
        out[s:s + 1_000_000] = np.einsum("ij,ij->i", user_vecs[u[s:s + 1_000_000]], item_vecs[i[s:s + 1_000_000]])
    return out
