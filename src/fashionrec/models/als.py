"""Matrix factorization for implicit feedback (Hu, Koren & Volinsky 2008) via `implicit`."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..config import ALSConfig
from .common import Fold, decay_weights, pair_dot, topk_dot


class ALSRetriever:
    name = "als"

    def __init__(self, cfg: ALSConfig, n_users: int, n_items: int, device: str = "cpu"):
        self.cfg, self.n_users, self.n_items, self.device = cfg, n_users, n_items, device

    def fit(self, fold: Fold) -> ALSRetriever:
        from implicit.als import AlternatingLeastSquares
        from threadpoolctl import threadpool_limits
        f = fold.fit
        w = decay_weights(f["days_back"].to_numpy(), fold.ref_day, 7 * self.cfg.time_decay_weeks)
        m = sp.csr_matrix((w * self.cfg.alpha, (f["cidx"].to_numpy(), f["aidx"].to_numpy())),
                          shape=(self.n_users, self.n_items))
        m.sum_duplicates()
        with threadpool_limits(1, "blas"):   # implicit runs its own threads; BLAS threads only slow it down
            model = AlternatingLeastSquares(factors=self.cfg.factors, regularization=self.cfg.regularization,
                                            iterations=self.cfg.iterations, use_gpu=False, random_state=0)
            model.fit(m, show_progress=False)
        self.U = np.asarray(model.user_factors, dtype=np.float32)
        self.V = np.asarray(model.item_factors, dtype=np.float32)
        self.allowed = fold.active_items()
        return self

    def recommend(self, users: np.ndarray, k: int):
        return topk_dot(self.U[users], self.V, k, self.allowed, self.device)

    def score(self, u: np.ndarray, i: np.ndarray) -> np.ndarray:
        return pair_dot(self.U, self.V, u, i)
