"""Pipeline configuration.

Every run is driven by one YAML file (see configs/). Values not present in the
YAML fall back to the defaults below, so a config only lists what it changes.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class DataConfig:
    raw_dir: str = "data/raw"            # articles.csv, customers.csv, transactions_train.csv, images/
    work_dir: str = "data/work"          # cleaned parquet + embeddings
    weeks_history: int = 12              # weeks of transactions kept (H&M has ~104)
    max_customers: int | None = 200_000  # sample of active customers (None = all)
    eval_users: int | None = 50_000      # users evaluated in the test week
    seed: int = 42


@dataclass
class EncoderConfig:
    kind: str = "clip"                   # "clip" (open_clip) or "dev" (no download, for tests)
    clip_model: str = "ViT-B-32"
    clip_pretrained: str = "laion2b_s34b_b79k"
    batch_size: int = 256
    image_size_stored: int = 256         # thumbnails written for the web app


@dataclass
class ALSConfig:
    factors: int = 128
    regularization: float = 0.01
    alpha: float = 40.0
    iterations: int = 15
    time_decay_weeks: float = 4.0        # newer purchases weigh more


@dataclass
class LightGCNConfig:
    dim: int = 64
    layers: int = 3
    epochs: int = 20
    batch_size: int = 16384
    lr: float = 1e-3
    l2: float = 1e-4


@dataclass
class TwoTowerConfig:
    dim: int = 64
    hidden: int = 256
    history_len: int = 20
    target_weeks: int = 4                # weeks of training targets inside the fit window
    epochs: int = 6
    batch_size: int = 2048
    lr: float = 2e-3
    temperature: float = 0.05
    content: str = "both"                # none | text | image | both  (main model)
    ablation: list[str] = field(default_factory=lambda: ["none", "text", "both"])


@dataclass
class RankerConfig:
    k_per_source: int = 40               # candidates from each retriever
    k_repurchase: int = 20
    k_popular: int = 20
    train_users: int | None = 60_000     # users with purchases in the label week
    neg_per_pos: int = 20                # negative subsampling for DeepFM
    lgbm_estimators: int = 400
    lgbm_lr: float = 0.05
    lgbm_leaves: int = 63
    deepfm_emb: int = 16
    deepfm_hidden: list[int] = field(default_factory=lambda: [256, 128])
    deepfm_epochs: int = 4
    deepfm_batch: int = 8192
    deepfm_lr: float = 1e-3


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    als: ALSConfig = field(default_factory=ALSConfig)
    lightgcn: LightGCNConfig = field(default_factory=LightGCNConfig)
    two_tower: TwoTowerConfig = field(default_factory=TwoTowerConfig)
    ranker: RankerConfig = field(default_factory=RankerConfig)
    artifacts_dir: str = "artifacts"
    device: str = "auto"                 # auto | cpu | cuda
    final_refit: bool = True             # refit retrievers on all weeks for serving
    serve_customers: int | None = None   # cap customers exported to serving (None = all sampled)

    @property
    def torch_device(self) -> str:
        if self.device != "auto":
            return self.device
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"

    @property
    def raw(self) -> Path:
        """Folder with the raw CSVs and images. On Kaggle it is found even if Kaggle moved it."""
        from .data.locate import find_raw_dir
        return find_raw_dir(self.data.raw_dir)

    @property
    def work(self) -> Path:
        return Path(self.data.work_dir)

    @property
    def artifacts(self) -> Path:
        return Path(self.artifacts_dir)


def _merge(dc, values: dict):
    for k, v in (values or {}).items():
        if not hasattr(dc, k):
            raise KeyError(f"Unknown config key: {k}")
        cur = getattr(dc, k)
        if dataclasses.is_dataclass(cur) and isinstance(v, dict):
            _merge(cur, v)
        else:
            setattr(dc, k, v)
    return dc


def load_config(path: str | Path | None = None, **overrides) -> Config:
    cfg = Config()
    if path:
        with open(path, encoding="utf-8") as f:
            _merge(cfg, yaml.safe_load(f) or {})
    _merge(cfg, overrides)
    return cfg
