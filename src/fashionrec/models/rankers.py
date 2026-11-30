"""Stage 2 rankers: LightGBM LambdaRank (strong tabular baseline) vs DeepFM written by hand.

DeepFM (Guo et al., IJCAI 2017) = FM component (all pairwise feature
interactions through shared field embeddings) + deep component (MLP on the
same embeddings) + linear term, trained end to end on purchase / no purchase.
Numeric features are fields too: their embedding vector is scaled by the value,
as in the original FM formulation.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from ..config import RankerConfig
from .candidates import CAT_FEATURES, DENSE_FEATURES, FEATURES


def cat_cardinalities(meta: dict) -> list[int]:
    out = []
    for c in CAT_FEATURES:
        key = c[2:]
        out.append(int(meta["item_cards"].get(key) or meta["user_cards"][key]) + 1)
    return out


# --------------------------------------------------------------------------- LightGBM
class LGBMRanker:
    name = "lightgbm"

    def __init__(self, cfg: RankerConfig):
        self.cfg = cfg

    def fit(self, df: pd.DataFrame) -> LGBMRanker:
        import lightgbm as lgb
        df = df.sort_values("cidx")
        groups = df.groupby("cidx", sort=False).size().to_numpy()
        self.model = lgb.LGBMRanker(
            objective="lambdarank", n_estimators=self.cfg.lgbm_estimators, learning_rate=self.cfg.lgbm_lr,
            num_leaves=self.cfg.lgbm_leaves, min_child_samples=20, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, lambdarank_truncation_level=20, verbose=-1, random_state=0)
        X = df[FEATURES].copy()
        for c in CAT_FEATURES:
            X[c] = X[c].astype("category")
        t = time.time()
        self.model.fit(X, df["label"], group=groups, categorical_feature=CAT_FEATURES)
        print(f"  lightgbm trained on {len(df):,} rows in {time.time() - t:.1f}s")
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = df[FEATURES].copy()
        for c in CAT_FEATURES:
            X[c] = X[c].astype("category")
        return self.model.predict(X)

    def importance(self) -> dict:
        imp = self.model.booster_.feature_importance("gain")
        return dict(sorted(zip(FEATURES, (float(x) for x in imp)), key=lambda kv: -kv[1]))


# --------------------------------------------------------------------------- DeepFM
class DeepFM(nn.Module):
    def __init__(self, cat_cards: list[int], n_dense: int, k: int = 16, hidden=(256, 128), dropout: float = 0.2):
        super().__init__()
        self.cat_emb = nn.ModuleList([nn.Embedding(c, k) for c in cat_cards])
        self.cat_lin = nn.ModuleList([nn.Embedding(c, 1) for c in cat_cards])
        self.dense_emb = nn.Parameter(torch.randn(n_dense, k) * 0.01)   # one vector per numeric field
        self.dense_lin = nn.Linear(n_dense, 1)
        for e in self.cat_emb:
            nn.init.normal_(e.weight, std=0.01)
        n_fields = len(cat_cards) + n_dense
        layers, d = [], n_fields * k
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.dnn = nn.Sequential(*layers)

    def forward(self, x_cat: torch.Tensor, x_dense: torch.Tensor) -> torch.Tensor:
        e_cat = torch.stack([emb(x_cat[:, j]) for j, emb in enumerate(self.cat_emb)], 1)      # B, Fc, k
        e_dense = x_dense.unsqueeze(-1) * self.dense_emb.unsqueeze(0)                         # B, Fd, k
        e = torch.cat([e_cat, e_dense], 1)                                                     # B, F, k
        linear = sum(lin(x_cat[:, j]) for j, lin in enumerate(self.cat_lin)) + self.dense_lin(x_dense)
        fm = 0.5 * (e.sum(dim=1).pow(2) - e.pow(2).sum(dim=1)).sum(1, keepdim=True)                   # pairwise terms
        deep = self.dnn(e.flatten(1))
        return (linear + fm + deep).squeeze(-1)


class DeepFMRanker:
    name = "deepfm"

    def __init__(self, cfg: RankerConfig, meta: dict, device: str = "cpu"):
        self.cfg, self.meta, self.device = cfg, meta, device

    def _dense(self, df: pd.DataFrame) -> np.ndarray:
        x = df[DENSE_FEATURES].to_numpy(np.float32)
        x = np.sign(x) * np.log1p(np.abs(x))
        return np.clip((x - self.mu) / self.sd, -5, 5).astype(np.float32)

    def _cats(self, df: pd.DataFrame) -> np.ndarray:
        x = df[CAT_FEATURES].to_numpy(np.int64)
        return np.minimum(np.maximum(x, 0), np.array(self.cards) - 1)

    def fit(self, df: pd.DataFrame, verbose: bool = True) -> DeepFMRanker:
        cfg, dev = self.cfg, self.device
        torch.manual_seed(0)
        rng = np.random.default_rng(0)
        pos = np.flatnonzero(df["label"].to_numpy() == 1)
        neg = np.flatnonzero(df["label"].to_numpy() == 0)
        neg = rng.choice(neg, min(len(neg), len(pos) * cfg.neg_per_pos), replace=False)
        tr = df.iloc[np.concatenate([pos, neg])]
        x = tr[DENSE_FEATURES].to_numpy(np.float32)
        x = np.sign(x) * np.log1p(np.abs(x))
        self.mu, self.sd = x.mean(axis=0), x.std(axis=0) + 1e-6
        self.cards = cat_cardinalities(self.meta)
        Xc = torch.as_tensor(self._cats(tr), device=dev)
        Xd = torch.as_tensor(self._dense(tr), device=dev)
        y = torch.as_tensor(tr["label"].to_numpy(np.float32), device=dev)
        self.model = DeepFM(self.cards, len(DENSE_FEATURES), cfg.deepfm_emb, tuple(cfg.deepfm_hidden)).to(dev)
        opt = torch.optim.Adam(self.model.parameters(), lr=cfg.deepfm_lr, weight_decay=1e-6)
        lossf = nn.BCEWithLogitsLoss()
        n = len(y)
        for ep in range(cfg.deepfm_epochs):
            self.model.train()
            perm = torch.randperm(n, device=dev)
            tot, t0 = 0.0, time.time()
            for s in range(0, n, cfg.deepfm_batch):
                b = perm[s:s + cfg.deepfm_batch]
                if len(b) < 2:
                    continue
                loss = lossf(self.model(Xc[b], Xd[b]), y[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item() * len(b)
            if verbose:
                print(f"  deepfm epoch {ep + 1}/{cfg.deepfm_epochs} logloss={tot / n:.4f} ({time.time() - t0:.1f}s)")
        self.model.eval()
        return self

    @torch.no_grad()
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        out = []
        for s in range(0, len(df), 200_000):
            part = df.iloc[s:s + 200_000]
            xc = torch.as_tensor(self._cats(part), device=self.device)
            xd = torch.as_tensor(self._dense(part), device=self.device)
            out.append(torch.sigmoid(self.model(xc, xd)).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0, np.float32)


def top_k_from_scores(df: pd.DataFrame, scores: np.ndarray, k: int, fallback: np.ndarray) -> dict[int, list]:
    """Per customer, sort candidates by score and pad with globally popular items."""
    d = pd.DataFrame({"cidx": df["cidx"].to_numpy(), "aidx": df["aidx"].to_numpy(), "s": scores})
    d = d.sort_values(["cidx", "s"], ascending=[True, False])
    d = d[d.groupby("cidx").cumcount() < k]
    out = d.groupby("cidx")["aidx"].apply(list).to_dict()
    for u, items in out.items():
        if len(items) < k:
            seen = set(items)
            items.extend([x for x in fallback if x not in seen][:k - len(items)])
    return out
