"""LightGCN (He et al., SIGIR 2020) on the customer-article purchase graph.

Each node starts with a free embedding; K rounds of normalised neighbour
averaging spread taste through the graph (customer -> article -> other
customers -> their articles). The final embedding is the mean over layers.
Trained with BPR loss and uniformly sampled negatives.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..config import LightGCNConfig
from .common import Fold, pair_dot, topk_dot


def normalized_adjacency(users: np.ndarray, items: np.ndarray, n_users: int, n_items: int, device: str):
    n = n_users + n_items
    rows = np.concatenate([users, items + n_users])
    cols = np.concatenate([items + n_users, users])
    deg = np.bincount(rows, minlength=n).astype(np.float32)
    dinv = np.power(np.maximum(deg, 1.0), -0.5)
    vals = dinv[rows] * dinv[cols]
    idx = torch.as_tensor(np.stack([rows, cols]), dtype=torch.long)
    return torch.sparse_coo_tensor(idx, torch.as_tensor(vals), (n, n), check_invariants=False).coalesce().to(device)


class LightGCN(nn.Module):
    def __init__(self, n_users: int, n_items: int, dim: int, layers: int):
        super().__init__()
        self.n_users, self.n_items, self.layers = n_users, n_items, layers
        self.emb = nn.Embedding(n_users + n_items, dim)
        nn.init.normal_(self.emb.weight, std=0.1)

    def propagate(self, adj) -> torch.Tensor:
        e = self.emb.weight
        acc = e
        for _ in range(self.layers):
            e = torch.sparse.mm(adj, e)
            acc = acc + e
        return acc / (self.layers + 1)


class LightGCNRetriever:
    name = "lightgcn"

    def __init__(self, cfg: LightGCNConfig, n_users: int, n_items: int, device: str = "cpu"):
        self.cfg, self.n_users, self.n_items, self.device = cfg, n_users, n_items, device

    def fit(self, fold: Fold, verbose: bool = True) -> LightGCNRetriever:
        cfg, dev = self.cfg, self.device
        torch.manual_seed(0)
        pairs = fold.fit[["cidx", "aidx"]].drop_duplicates().to_numpy().copy()
        adj = normalized_adjacency(pairs[:, 0], pairs[:, 1], self.n_users, self.n_items, dev)
        model = LightGCN(self.n_users, self.n_items, cfg.dim, cfg.layers).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
        pu = torch.as_tensor(pairs[:, 0], device=dev)
        pi = torch.as_tensor(pairs[:, 1], device=dev)
        item_pool = torch.as_tensor(np.unique(pairs[:, 1]), device=dev)
        n = len(pairs)
        for ep in range(cfg.epochs):
            t0, tot = time.time(), 0.0
            perm = torch.randperm(n, device=dev)
            for s in range(0, n, cfg.batch_size):
                b = perm[s:s + cfg.batch_size]
                u, i = pu[b], pi[b]
                j = item_pool[torch.randint(len(item_pool), (len(b),), device=dev)]
                out = model.propagate(adj)
                eu, ei, ej = out[u], out[i + self.n_users], out[j + self.n_users]
                loss = -F.logsigmoid((eu * ei).sum(dim=1) - (eu * ej).sum(dim=1)).mean()
                e0 = model.emb.weight
                reg = (e0[u].pow(2).sum() + e0[i + self.n_users].pow(2).sum()
                       + e0[j + self.n_users].pow(2).sum()) / (2 * len(b))
                loss = loss + cfg.l2 * reg
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item() * len(b)
            if verbose:
                print(f"  lightgcn epoch {ep + 1}/{cfg.epochs} loss={tot / n:.4f} ({time.time() - t0:.1f}s)")
        with torch.no_grad():
            out = model.propagate(adj).cpu().numpy()
        self.U, self.V = out[:self.n_users], out[self.n_users:]
        self.model_state = {k: v.cpu() for k, v in model.state_dict().items()}
        self.allowed = fold.active_items()
        return self

    def recommend(self, users: np.ndarray, k: int):
        return topk_dot(self.U[users], self.V, k, self.allowed, self.device)

    def score(self, u: np.ndarray, i: np.ndarray) -> np.ndarray:
        return pair_dot(self.U, self.V, u, i)
