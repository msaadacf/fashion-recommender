"""Ranking metrics. MAP@12 is the official H&M competition metric."""
from __future__ import annotations

import numpy as np


def apk(actual: set, predicted, k: int = 12) -> float:
    if not actual:
        return 0.0
    score, hits = 0.0, 0
    seen = set()
    for i, p in enumerate(list(predicted)[:k]):
        if p in actual and p not in seen:
            hits += 1
            score += hits / (i + 1.0)
        seen.add(p)
    return score / min(len(actual), k)


def map_at_k(actual: dict, predicted: dict, k: int = 12) -> float:
    """Mean over users in `actual`; users missing from `predicted` score 0."""
    return float(np.mean([apk(a, predicted.get(u, []), k) for u, a in actual.items()])) if actual else 0.0


def recall_at_k(actual: dict, predicted: dict, k: int) -> float:
    vals = [len(a & set(list(predicted.get(u, []))[:k])) / len(a) for u, a in actual.items() if a]
    return float(np.mean(vals)) if vals else 0.0


def ndcg_at_k(actual: dict, predicted: dict, k: int = 12) -> float:
    out = []
    for u, a in actual.items():
        pred = list(predicted.get(u, []))[:k]
        dcg = sum(1.0 / np.log2(i + 2) for i, p in enumerate(pred) if p in a)
        idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(a), k)))
        out.append(dcg / idcg if idcg else 0.0)
    return float(np.mean(out)) if out else 0.0


def evaluate(actual: dict, predicted: dict) -> dict:
    return {
        "map@12": round(map_at_k(actual, predicted, 12), 5),
        "recall@12": round(recall_at_k(actual, predicted, 12), 5),
        "ndcg@12": round(ndcg_at_k(actual, predicted, 12), 5),
        "recall@100": round(recall_at_k(actual, predicted, 100), 5),
    }
