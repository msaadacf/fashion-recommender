"""Export the CLIP image + text encoders to ONNX so the API runs without PyTorch.

    python -m fashionrec.pipeline.export_clip --config configs/full.yaml
    python -m fashionrec.pipeline.export_clip --random-weights --out /tmp/x   # offline smoke test

Also copies the BPE vocabulary and checks that ONNX outputs match PyTorch.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import torch

from ..config import load_config
from ..onnx_util import export_batched


class _Visual(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, pixels):
        return self.m.encode_image(pixels)


class _Text(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, tokens):
        return self.m.encode_text(tokens)


def export(model_name: str, pretrained: str | None, out: Path) -> None:
    import onnxruntime as ort
    import open_clip
    from PIL import Image

    from ..serving.clip_runtime import ClipTokenizer, preprocess

    out.mkdir(parents=True, exist_ok=True)
    model, _, pre = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
    model.eval()
    tok = open_clip.get_tokenizer(model_name)
    vocab = Path(open_clip.__file__).parent / "bpe_simple_vocab_16e6.txt.gz"
    shutil.copy(vocab, out / vocab.name)

    pixels = torch.randn(2, 3, 224, 224)
    tokens = tok(["a red summer dress", "black slim jeans"])
    export_batched(_Visual(model), (pixels,), out / "clip_visual.onnx", ["pixels"], ["emb"])
    export_batched(_Text(model), (tokens,), out / "clip_text.onnx", ["tokens"], ["emb"])

    # ---- parity checks: tokenizer, preprocessing, encoders ----
    mine = ClipTokenizer(out / vocab.name)
    texts = ["Relaxed-fit hoodie in soft sweatshirt fabric!", "Jeans 5-pocket, slim fit", "Café crème blouse"]
    assert (mine(texts) == tok(texts).numpy()).all(), "tokenizer mismatch"
    img = Image.fromarray((np.random.default_rng(0).random((300, 200, 3)) * 255).astype(np.uint8))
    diff = np.abs(preprocess(img) - pre(img).numpy()).max()
    assert diff < 0.05, f"preprocess mismatch {diff}"
    with torch.no_grad():
        ref_v = model.encode_image(pixels).numpy()
        ref_t = model.encode_text(tokens).numpy()
    v = ort.InferenceSession(str(out / "clip_visual.onnx")).run(None, {"pixels": pixels.numpy()})[0]
    t = ort.InferenceSession(str(out / "clip_text.onnx")).run(None, {"tokens": tokens.numpy()})[0]
    assert np.abs(v - ref_v).max() < 1e-3 and np.abs(t - ref_t).max() < 1e-3, "onnx mismatch"
    print(f"exported CLIP {model_name}/{pretrained} to {out} (tokenizer, preprocessing and outputs verified)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/full.yaml")
    ap.add_argument("--out", default=None, help="defaults to the config's artifacts_dir")
    ap.add_argument("--random-weights", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    export(cfg.encoder.clip_model, None if a.random_weights else cfg.encoder.clip_pretrained,
           Path(a.out or cfg.artifacts_dir))


if __name__ == "__main__":
    main()
