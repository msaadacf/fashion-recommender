"""Compute image and text embeddings for every article and write web thumbnails (one pass).

Outputs in work_dir:
  img_emb.npy   float16 [n_items, 512]  (articles without a photo get their text vector)
  txt_emb.npy   float16 [n_items, 512]
  thumbs/       small JPEGs used by the web app (uploaded to object storage later)
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from .encoders import get_encoder, load_image


def _save_thumb(im, dst: Path, size: int) -> None:
    if dst.exists():
        return
    im = im.copy()
    im.thumbnail((size, int(size * 1.5)))
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst, quality=82, optimize=True)


def embed_items(cfg: Config, make_thumbs: bool = True) -> None:
    work, raw = cfg.work, Path(cfg.data.raw_dir)
    art = pd.read_parquet(work / "articles.parquet")
    enc = get_encoder(cfg.encoder.kind, cfg.encoder.clip_model, cfg.encoder.clip_pretrained, cfg.torch_device)
    bs = cfg.encoder.batch_size
    n = len(art)

    txt = np.zeros((n, enc.dim), np.float32)
    texts = art["text"].tolist()
    for s in range(0, n, bs):
        txt[s:s + bs] = enc.encode_texts(texts[s:s + bs])
    print(f"text embeddings: {txt.shape}")

    img = txt.copy()
    paths = [raw / "images" / p for p in art["image_path"]]
    thumbs = [work / "thumbs" / p for p in art["image_path"]]
    has = art["has_image"].to_numpy()
    idx = np.flatnonzero(has)
    size = cfg.encoder.image_size_stored

    def load(i):
        im = load_image(paths[i])
        if im is not None and make_thumbs:
            _save_thumb(im, thumbs[i], size)
        return im

    with ThreadPoolExecutor(8) as pool:
        for s in range(0, len(idx), bs):
            chunk = idx[s:s + bs]
            ims = list(pool.map(load, chunk))
            ok = [i for i, im in zip(chunk, ims) if im is not None]
            if ok:
                img[ok] = enc.encode_images([im for im in ims if im is not None])
            if (s // bs) % 50 == 0:
                print(f"  images {s + len(chunk):,}/{len(idx):,}")
    print(f"image embeddings: {img.shape} ({len(idx):,} with photos); thumbnails in {work / 'thumbs'}")

    np.save(work / "img_emb.npy", img.astype(np.float16))
    np.save(work / "txt_emb.npy", txt.astype(np.float16))


def load_content(cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    return (np.load(cfg.work / "img_emb.npy").astype(np.float32),
            np.load(cfg.work / "txt_emb.npy").astype(np.float32))

