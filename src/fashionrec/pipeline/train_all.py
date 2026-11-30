"""End-to-end training, evaluation and export.

    python -m fashionrec.pipeline.train_all --config configs/sample.yaml

Folds (see models/common.py):
  train fold  (label week 1): retrievers fit on weeks >= 2, rankers learn from week-1 purchases
  test fold   (label week 0): retrievers refit on weeks >= 1, everything is scored on week-0 purchases
  prod fold   (no labels)   : retrievers refit on all weeks, recommendations exported for serving
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from ..config import Config, load_config
from ..data.prepare import prepare
from ..eval.metrics import evaluate
from ..features.embed_items import embed_items
from ..models.als import ALSRetriever
from ..models.baselines import Popularity, Repurchase
from ..models.candidates import build_features, generate_candidates
from ..models.common import Data, Fold, make_fold
from ..models.lightgcn import LightGCNRetriever
from ..models.rankers import DeepFMRanker, LGBMRanker, top_k_from_scores
from ..models.two_tower import TwoTowerRetriever
from .export import export_artifacts


class Timer:
    def __init__(self):
        self.t = {}

    def __call__(self, name):
        timer = self

        class _T:
            def __enter__(self):
                print(f"\n=== {name} ===")
                self.s = time.time()

            def __exit__(self, *a):
                timer.t[name] = round(time.time() - self.s, 1)
                print(f"--- {name}: {timer.t[name]}s")
        return _T()


def fit_retrievers(cfg: Config, data: Data, fold: Fold) -> dict:
    dev = cfg.torch_device
    r = {}
    r["popular"] = Popularity(data.n_items).fit(fold)
    r["repurchase"] = Repurchase().fit(fold)
    t = time.time()
    r["als"] = ALSRetriever(cfg.als, data.n_users, data.n_items, dev).fit(fold)
    print(f"  als fitted in {time.time() - t:.1f}s")
    r["lightgcn"] = LightGCNRetriever(cfg.lightgcn, data.n_users, data.n_items, dev).fit(fold)
    r["two_tower"] = TwoTowerRetriever(cfg.two_tower, data, device=dev).fit(fold)
    return r


def sample_users(fold: Fold, n: int | None, seed: int) -> np.ndarray:
    users = np.unique(fold.labels["cidx"].to_numpy())
    if n and len(users) > n:
        users = np.sort(np.random.default_rng(seed).choice(users, n, replace=False))
    return users


def retriever_metrics(ret: dict, users: np.ndarray, actual: dict) -> dict:
    out = {}
    for name in ["popular", "als", "lightgcn", "two_tower"]:
        idx, _ = ret[name].recommend(users, 100)
        out[name] = evaluate(actual, dict(zip(users.tolist(), idx.tolist())))
    # classic H&M baseline: what you bought recently, then trending items
    rc = ret["repurchase"].candidates(users, 12)
    pred = rc.groupby("cidx")["aidx"].apply(list).to_dict()
    pop = ret["popular"].order[:100].tolist()
    pred = {u: (pred.get(u, []) + [x for x in pop if x not in set(pred.get(u, []))])[:100] for u in users.tolist()}
    out["repurchase+popular"] = evaluate(actual, pred)
    return out


def candidate_recall(cands: pd.DataFrame, fold: Fold, users: np.ndarray) -> dict:
    actual = fold.actual(users)
    got = cands.groupby("cidx")["aidx"].apply(set).to_dict()
    hits = sum(len(a & got.get(u, set())) for u, a in actual.items())
    total = sum(len(a) for a in actual.values())
    return {"candidate_recall": round(hits / max(total, 1), 4),
            "candidates_per_user": round(len(cands) / max(len(users), 1), 1)}


def cold_start_eval(cfg: Config, data: Data, fold: Fold, ret: dict) -> dict:
    """Can we place brand-new articles (no sales before the test week) in front of the right customers?
    Each customer who bought a new article gets the new articles ranked; we report recall@10."""
    seen = set(np.unique(fold.fit["aidx"]).tolist())
    lab = fold.labels
    cold_items = np.array(sorted(set(lab["aidx"].tolist()) - seen))
    if len(cold_items) < 10:
        return {"note": "too few new articles in the test week"}
    cold_lab = lab[lab["aidx"].isin(set(cold_items.tolist()))]
    users = np.unique(cold_lab["cidx"].to_numpy())
    if cfg.data.eval_users and len(users) > cfg.data.eval_users:
        users = np.sort(np.random.default_rng(1).choice(users, cfg.data.eval_users, replace=False))
    actual = cold_lab[cold_lab["cidx"].isin(set(users.tolist()))].groupby("cidx")["aidx"].apply(set).to_dict()
    res = {"n_new_articles": len(cold_items), "n_customers": len(users)}

    rng = np.random.default_rng(0)
    rand = {u: rng.choice(cold_items, min(10, len(cold_items)), replace=False).tolist() for u in users.tolist()}
    res["random"] = round(evaluate(actual, rand)["recall@12"], 4)
    # attribute popularity: rank new articles by recent sales of their product type x colour
    art = data.articles
    f = fold.fit[fold.fit["week"] <= fold.label_week + 4]
    key = art["i_product_type_no"].astype(str) + "_" + art["i_colour_group_code"].astype(str)
    pop_key = key.iloc[f["aidx"]].value_counts()
    s = key.iloc[cold_items].map(pop_key).fillna(0).to_numpy()
    top = cold_items[np.argsort(-s)][:10].tolist()
    res["attribute_popularity"] = round(evaluate(actual, {u: top for u in users.tolist()})["recall@12"], 4)

    variants = {cfg.two_tower.content: ret["two_tower"]}
    for mode in cfg.two_tower.ablation:
        if mode not in variants:
            variants[mode] = TwoTowerRetriever(cfg.two_tower, data, content=mode, device=cfg.torch_device).fit(fold)
    for mode, model in variants.items():
        idx, _ = model.recommend(users, 10, allowed=cold_items)
        m = evaluate(actual, dict(zip(users.tolist(), idx.tolist())))
        res[f"two_tower[{mode}]"] = round(m["recall@12"], 4)
    res["metric"] = "recall@10 among new articles"
    return res


def run(cfg: Config, skip_prepare: bool = False) -> dict:
    T = Timer()
    cfg.artifacts.mkdir(parents=True, exist_ok=True)
    if not skip_prepare or not (cfg.work / "tx.parquet").exists():
        with T("prepare data"):
            prepare(cfg)
    if not skip_prepare or not (cfg.work / "img_emb.npy").exists():
        with T("embed articles (image + text)"):
            embed_items(cfg)
    data = Data.load(cfg)
    report = {"config": {"encoder": cfg.encoder.kind, "clip_model": cfg.encoder.clip_model,
                         "weeks_history": cfg.data.weeks_history, "n_customers": data.n_users,
                         "n_articles": data.n_items, "n_transactions": len(data.tx),
                         "device": cfg.torch_device}}

    # ---------------- train fold: learn the rankers ----------------
    fold_tr = make_fold(data, "train", 1)
    with T("train fold: retrievers"):
        ret_tr = fit_retrievers(cfg, data, fold_tr)
    with T("train fold: candidates + features"):
        users_tr = sample_users(fold_tr, cfg.ranker.train_users, cfg.data.seed)
        cands = generate_candidates(fold_tr, users_tr, ret_tr, ret_tr["popular"], ret_tr["repurchase"], cfg.ranker)
        report["train_candidates"] = candidate_recall(cands, fold_tr, users_tr)
        feats_tr = build_features(cands, fold_tr, data, ret_tr, ret_tr["popular"], ret_tr["repurchase"])
        print(f"  {len(feats_tr):,} rows, positive rate {feats_tr['label'].mean():.4f}")
    with T("train rankers"):
        lgbm = LGBMRanker(cfg.ranker).fit(feats_tr)
        deepfm = DeepFMRanker(cfg.ranker, data.meta, cfg.torch_device).fit(feats_tr)
    del feats_tr, cands, ret_tr

    # ---------------- test fold: honest evaluation on the last week ----------------
    fold_te = make_fold(data, "test", 0)
    with T("test fold: retrievers"):
        ret_te = fit_retrievers(cfg, data, fold_te)
    users_te = sample_users(fold_te, cfg.data.eval_users, cfg.data.seed + 1)
    actual = fold_te.actual(users_te)
    with T("evaluate"):
        report["retrievers"] = retriever_metrics(ret_te, users_te, actual)
        cands = generate_candidates(fold_te, users_te, ret_te, ret_te["popular"], ret_te["repurchase"], cfg.ranker)
        report["test_candidates"] = candidate_recall(cands, fold_te, users_te)
        feats_te = build_features(cands, fold_te, data, ret_te, ret_te["popular"], ret_te["repurchase"])
        fallback = ret_te["popular"].order[:100]
        report["rankers"] = {}
        for model in (lgbm, deepfm):
            pred = top_k_from_scores(feats_te, model.predict(feats_te), 12, fallback)
            report["rankers"][model.name] = evaluate(actual, pred)
        report["lightgbm_feature_importance"] = dict(list(lgbm.importance().items())[:15])
        report["n_eval_customers"] = len(users_te)
    with T("cold start: new articles"):
        report["cold_start"] = cold_start_eval(cfg, data, fold_te, ret_te)
    del feats_te, cands

    # ---------------- production fold: refit and export ----------------
    fold_pr = make_fold(data, "prod", -1)
    if cfg.final_refit:
        with T("prod: refit retrievers on all weeks"):
            ret_pr = fit_retrievers(cfg, data, fold_pr)
    else:
        ret_pr = ret_te
        ret_pr["popular"] = Popularity(data.n_items).fit(fold_pr)
        ret_pr["repurchase"] = Repurchase().fit(fold_pr)
    with T("prod: score and export"):
        report["timings_s"] = T.t
        export_artifacts(cfg, data, fold_pr, ret_pr, {"lightgbm": lgbm, "deepfm": deepfm}, report)
    print("\n" + json.dumps({k: report[k] for k in ("retrievers", "rankers", "cold_start")}, indent=2))
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sample.yaml")
    ap.add_argument("--skip-prepare", action="store_true", help="reuse prepared data and embeddings")
    a = ap.parse_args()
    run(load_config(a.config), skip_prepare=a.skip_prepare)


if __name__ == "__main__":
    main()

