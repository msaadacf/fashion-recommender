"""Two-tower retrieval with multimodal item features.

Item tower:  [CLIP image vector | CLIP text vector | product attribute embeddings | item-ID embedding] -> MLP -> 64-d
User tower:  [mean of item-tower vectors of the last 20 purchases | customer attributes | log #purchases] -> MLP -> 64-d
Score:       dot product of the two (cosine, both L2-normalised).

Trained with in-batch sampled softmax plus logQ correction (Yi et al., RecSys 2019),
so popular items are not over-recommended just because they appear often as negatives.

Because the item tower reads content, an article with zero sales still gets a
sensible vector. That is how new arrivals are recommended (cold start), and
`content` = none | text | image | both lets us measure how much photos help.
The ID embedding starts at zero, so a never-seen item relies purely on content.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from ..config import TwoTowerConfig
from ..onnx_util import export_batched
from .common import Data, Fold, build_histories, pair_dot, topk_dot


class ItemTower(nn.Module):
    def __init__(self, content: torch.Tensor | None, cats: torch.Tensor, cards: list[int], dim: int,
                 hidden: int, use_id: bool = True):
        super().__init__()
        self.register_buffer("cats", cats)
        if content is not None:
            self.register_buffer("content", content)
        else:
            self.content = None
        self.cat_embs = nn.ModuleList([nn.Embedding(c, 16) for c in cards])
        self.id_emb = nn.Embedding(cats.shape[0], 32) if use_id else None
        if self.id_emb is not None:
            nn.init.zeros_(self.id_emb.weight)
        in_dim = 16 * len(cards) + (content.shape[1] if content is not None else 0) + (32 if use_id else 0)
        self.mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
                                 nn.Dropout(0.1), nn.Linear(hidden, dim))

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        c = self.cats[idx]
        parts = [emb(c[..., j]) for j, emb in enumerate(self.cat_embs)]
        if self.content is not None:
            parts.append(self.content[idx])
        if self.id_emb is not None:
            parts.append(self.id_emb(idx))
        return F.normalize(self.mlp(torch.cat(parts, -1)), dim=-1)


class UserTower(nn.Module):
    """Pure function of (history vector, history length, customer attributes) so it can be
    exported to ONNX and run in the API for brand new shoppers."""

    def __init__(self, cards: list[int], dim: int, hidden: int):
        super().__init__()
        self.cat_embs = nn.ModuleList([nn.Embedding(c, 8) for c in cards])
        self.mlp = nn.Sequential(nn.Linear(dim + 8 * len(cards) + 1, hidden), nn.LayerNorm(hidden), nn.GELU(),
                                 nn.Dropout(0.1), nn.Linear(hidden, dim))

    def forward(self, hist_mean: torch.Tensor, hist_len: torch.Tensor, ucats: torch.Tensor) -> torch.Tensor:
        parts = [hist_mean, torch.log1p(hist_len.float()).unsqueeze(-1)]
        parts += [emb(ucats[:, j]) for j, emb in enumerate(self.cat_embs)]
        return F.normalize(hist_mean + self.mlp(torch.cat(parts, -1)), dim=-1)


class TwoTower(nn.Module):
    def __init__(self, item: ItemTower, user: UserTower, user_cats: torch.Tensor):
        super().__init__()
        self.item, self.user = item, user
        self.register_buffer("user_cats", user_cats)

    def user_vec(self, uidx: torch.Tensor, hist: torch.Tensor) -> torch.Tensor:
        mask = (hist >= 0).float()
        iv = self.item(hist.clamp(min=0)) * mask.unsqueeze(-1)
        n = mask.sum(dim=1)
        mean = iv.sum(dim=1) / n.clamp(min=1).unsqueeze(-1)
        return self.user(mean, n, self.user_cats[uidx])


def content_matrix(data: Data, mode: str) -> np.ndarray | None:
    if mode == "none":
        return None
    if mode == "text":
        return data.txt_emb
    if mode == "image":
        return data.img_emb
    return np.concatenate([data.img_emb, data.txt_emb], 1)


class TwoTowerRetriever:
    def __init__(self, cfg: TwoTowerConfig, data: Data, content: str | None = None, device: str = "cpu"):
        self.cfg, self.data, self.device = cfg, data, device
        self.content = content or cfg.content
        self.name = "two_tower" if self.content == cfg.content else f"two_tower_{self.content}"

    def _build(self) -> TwoTower:
        d, dev, cfg = self.data, self.device, self.cfg
        cm = content_matrix(d, self.content)
        item = ItemTower(None if cm is None else torch.as_tensor(cm.copy(), dtype=torch.float32),
                         torch.as_tensor(d.item_cats.copy()), list(d.meta["item_cards"].values()), cfg.dim, cfg.hidden)
        user = UserTower(list(d.meta["user_cards"].values()), cfg.dim, cfg.hidden)
        return TwoTower(item, user, torch.as_tensor(d.user_cats.copy())).to(dev)

    def _training_examples(self, fold: Fold):
        """(user, history, target item) for each purchase in the last `target_weeks` of the fit window,
        with history taken strictly before the target week (no leakage)."""
        cfg, fit = self.cfg, fold.fit
        first = fold.label_week + 1
        U, H, I = [], [], []
        for w in range(first, first + cfg.target_weeks):
            tgt = fit[fit["week"] == w][["cidx", "aidx"]].drop_duplicates()
            if tgt.empty:
                continue
            users = tgt["cidx"].unique()
            hist = build_histories(fit[fit["week"] > w], users, cfg.history_len)
            row = pd.Series(np.arange(len(users)), index=users).loc[tgt["cidx"]].to_numpy()
            U.append(tgt["cidx"].to_numpy())
            H.append(hist[row])
            I.append(tgt["aidx"].to_numpy())
        return np.concatenate(U), np.concatenate(H), np.concatenate(I)

    def fit(self, fold: Fold, verbose: bool = True) -> TwoTowerRetriever:
        cfg, dev = self.cfg, self.device
        torch.manual_seed(0)
        np.random.seed(0)
        u, h, i = self._training_examples(fold)
        counts = np.bincount(i, minlength=self.data.n_items).astype(np.float32)
        logq = torch.as_tensor(np.log(np.maximum(counts, 1) / counts.sum()), device=dev)
        model = self._build()
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-5)
        U, H, I = (torch.as_tensor(x, device=dev) for x in (u, h, i))
        n = len(u)
        for ep in range(cfg.epochs):
            model.train()
            t0, tot = time.time(), 0.0
            perm = torch.randperm(n, device=dev)
            for s in range(0, n, cfg.batch_size):
                b = perm[s:s + cfg.batch_size]
                uv = model.user_vec(U[b], H[b])
                iv = model.item(I[b])
                logits = uv @ iv.T / cfg.temperature - logq[I[b]].unsqueeze(0)
                same = I[b].unsqueeze(0) == I[b].unsqueeze(1)
                logits = logits.masked_fill(same & ~torch.eye(len(b), dtype=torch.bool, device=dev), -1e9)
                loss = F.cross_entropy(logits, torch.arange(len(b), device=dev))
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item() * len(b)
            if verbose:
                print(f"  {self.name} epoch {ep + 1}/{cfg.epochs} loss={tot / n:.4f} "
                      f"({n:,} examples, {time.time() - t0:.1f}s)")
        self.model = model.eval()
        self.V = self.item_vectors()
        self.U = self.user_vectors(fold, np.arange(self.data.n_users))
        self.allowed = fold.active_items()
        return self

    @torch.no_grad()
    def item_vectors(self) -> np.ndarray:
        out = []
        for s in range(0, self.data.n_items, 65536):
            idx = torch.arange(s, min(s + 65536, self.data.n_items), device=self.device)
            out.append(self.model.item(idx).cpu().numpy())
        return np.concatenate(out)

    @torch.no_grad()
    def user_vectors(self, fold: Fold, users: np.ndarray) -> np.ndarray:
        hist = build_histories(fold.fit, users, self.cfg.history_len)
        out = []
        for s in range(0, len(users), 16384):
            uu = torch.as_tensor(users[s:s + 16384], device=self.device)
            hh = torch.as_tensor(hist[s:s + 16384], device=self.device)
            out.append(self.model.user_vec(uu, hh).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.cfg.dim), np.float32)

    def recommend(self, users: np.ndarray, k: int, allowed: np.ndarray | None = None):
        return topk_dot(self.U[users], self.V, k, self.allowed if allowed is None else allowed, self.device)

    def score(self, u: np.ndarray, i: np.ndarray) -> np.ndarray:
        return pair_dot(self.U, self.V, u, i)

    def export_user_tower_onnx(self, path: str) -> None:
        user = self.model.user.cpu().eval()
        g = len(self.data.meta["user_cards"])
        args = (torch.zeros(2, self.cfg.dim), torch.ones(2), torch.zeros(2, g, dtype=torch.long))
        export_batched(user, args, path, ["hist_mean", "hist_len", "ucats"], ["user_vec"])
        self.model.user.to(self.device)
