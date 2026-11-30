"""Image and text encoders that map products and queries into one vector space.

ClipEncoder  - open_clip (default ViT-B-32 trained on LAION-2B). Text and image
               vectors share one space, so "red summer dress" can find photos.
DevEncoder   - no download, deterministic, used for tests and the synthetic sample.
               Image vector = colour histogram + silhouette, text vector = hashed words.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
from PIL import Image

DIM = 512


def _l2(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


class DevEncoder:
    name = "dev"
    dim = DIM

    def __init__(self, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.proj = rng.normal(0, 1, (64 + 16 * 24, DIM)).astype(np.float32) / 20

    def _img_feat(self, img: Image.Image) -> np.ndarray:
        img = img.convert("RGB").resize((32, 48))
        a = np.asarray(img).astype(np.float32) / 255.0
        bg = np.median(np.concatenate([a[0], a[-1]]), axis=0)
        mask = np.abs(a - bg).sum(-1) > 0.12
        px = a[mask] if mask.sum() > 10 else a.reshape(-1, 3)
        q = np.clip((px * 4).astype(int), 0, 3)
        hist = np.bincount(q[:, 0] * 16 + q[:, 1] * 4 + q[:, 2], minlength=64).astype(np.float32)
        hist = hist / hist.sum()
        sil = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize((16, 24))).astype(np.float32) / 255
        return np.concatenate([hist * 4, sil.ravel() * 0.5])

    def encode_images(self, images: list[Image.Image]) -> np.ndarray:
        if not images:
            return np.zeros((0, DIM), np.float32)
        f = np.stack([self._img_feat(im) for im in images])
        return _l2(f @ self.proj)

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), DIM), np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z]+", t.lower()):
                h = int(hashlib.md5(w.encode()).hexdigest(), 16)
                out[i, h % DIM] += 1.0 if (h >> 20) & 1 else -1.0
        return _l2(out)


class ClipEncoder:
    name = "clip"

    def __init__(self, model: str = "ViT-B-32", pretrained: str = "laion2b_s34b_b79k", device: str = "cpu"):
        import open_clip
        import torch
        self.torch = torch
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model, pretrained=pretrained)
        self.tokenizer = open_clip.get_tokenizer(model)
        self.model = self.model.to(device).eval()
        self.device = device
        self.dim = self.model.text_projection.shape[1] if hasattr(self.model, "text_projection") else DIM

    def encode_images(self, images: list[Image.Image]) -> np.ndarray:
        if not images:
            return np.zeros((0, self.dim), np.float32)
        x = self.torch.stack([self.preprocess(im.convert("RGB")) for im in images]).to(self.device)
        with self.torch.no_grad(), self.torch.autocast(self.device, enabled=self.device == "cuda"):
            e = self.model.encode_image(x).float()
        return _l2(e.cpu().numpy())

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        tok = self.tokenizer(texts).to(self.device)
        with self.torch.no_grad(), self.torch.autocast(self.device, enabled=self.device == "cuda"):
            e = self.model.encode_text(tok).float()
        return _l2(e.cpu().numpy())


def get_encoder(kind: str, model: str = "ViT-B-32", pretrained: str = "laion2b_s34b_b79k", device: str = "cpu"):
    if kind == "dev":
        return DevEncoder()
    if kind == "clip":
        return ClipEncoder(model, pretrained, device)
    raise ValueError(kind)


def load_image(path: Path, max_side: int | None = 512) -> Image.Image | None:
    """Open an image; for JPEGs, `draft` decodes at reduced resolution (H&M photos are ~1750 px,
    CLIP needs 224), which makes loading several times faster."""
    try:
        with Image.open(path) as im:
            if max_side and im.format == "JPEG":
                im.draft("RGB", (max_side, max_side))
            return im.convert("RGB")
    except (FileNotFoundError, OSError):
        return None
