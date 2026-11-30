"""Simple but strong retrievers: trending items and "buy again"."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import Fold, decay_weights


class Popularity:
    """Time-decayed sales count; recent weeks dominate (fashion is seasonal)."""
    name = "popular"

    def fit(self, fold: Fold, half_life_days: float = 7.0) -> Popularity:
        w = decay_weights(fold.fit["days_back"].to_numpy(), fold.ref_day, half_life_days)
        self.scores = np.bincount(fold.fit["aidx"], weights=w, minlength=self.n_items).astype(np.float32)
        self.order = np.argsort(-self.scores)
        return self

    def __init__(self, n_items: int):
        self.n_items = n_items

    def recommend(self, users: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        top = self.order[:k]
        return np.tile(top, (len(users), 1)), np.tile(self.scores[top], (len(users), 1))

    def score(self, u: np.ndarray, i: np.ndarray) -> np.ndarray:
        return self.scores[i]


class Repurchase:
    """Items the customer bought recently, weighted by recency. Very strong on H&M."""
    name = "repurchase"

    def fit(self, fold: Fold, weeks: int = 8, half_life_days: float = 14.0) -> Repurchase:
        f = fold.fit[fold.fit["week"] <= fold.label_week + weeks]
        w = decay_weights(f["days_back"].to_numpy(), fold.ref_day, half_life_days)
        self.table = (pd.DataFrame({"cidx": f["cidx"].to_numpy(), "aidx": f["aidx"].to_numpy(), "w": w})
                      .groupby(["cidx", "aidx"], as_index=False)["w"].sum())
        self.lookup = pd.Series(self.table["w"].to_numpy(),
                                index=pd.MultiIndex.from_arrays([self.table["cidx"], self.table["aidx"]]))
        return self

    def candidates(self, users: np.ndarray, k: int) -> pd.DataFrame:
        t = self.table[self.table["cidx"].isin(set(users.tolist()))]
        t = t.sort_values(["cidx", "w"], ascending=[True, False])
        return t[t.groupby("cidx").cumcount() < k].rename(columns={"w": "score"})

    def score(self, u: np.ndarray, i: np.ndarray) -> np.ndarray:
        idx = pd.MultiIndex.from_arrays([u, i])
        return self.lookup.reindex(idx).fillna(0.0).to_numpy(np.float32)
