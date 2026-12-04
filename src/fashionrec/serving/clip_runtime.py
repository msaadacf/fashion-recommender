"""Query-time encoders for the API, with no PyTorch dependency.

OnnxClip  runs the CLIP image and text encoders exported by
          `python -m fashionrec.pipeline.export_clip` through onnxruntime.
          The BPE tokenizer below is a faithful copy of OpenAI CLIP's
          SimpleTokenizer, so the API image stays small (no torch).
DevRuntime wraps the dependency-free DevEncoder for local runs on the sample.
"""
from __future__ import annotations

import gzip
import html
import re
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)


@lru_cache
def _bytes_to_unicode() -> dict:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def _pairs(word):
    return {(word[i], word[i + 1]) for i in range(len(word) - 1)}


class ClipTokenizer:
    def __init__(self, bpe_path: str | Path, context_length: int = 77):
        import regex
        self.byte_encoder = _bytes_to_unicode()
        with gzip.open(bpe_path) as f:
            merges = f.read().decode("utf-8").split("\n")[1:49152 - 256 - 2 + 1]
        merges = [tuple(m.split()) for m in merges]
        vocab = list(self.byte_encoder.values())
        vocab = vocab + [v + "</w>" for v in vocab] + ["".join(m) for m in merges]
        vocab += ["<start_of_text>", "<end_of_text>"]
        self.encoder = {v: i for i, v in enumerate(vocab)}
        self.bpe_ranks = {m: i for i, m in enumerate(merges)}
        self.cache = {"<start_of_text>": "<start_of_text>", "<end_of_text>": "<end_of_text>"}
        self.pat = regex.compile(r"""<start_of_text>|<end_of_text>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+""",
                                 regex.IGNORECASE)
        self.regex = regex
        self.sot, self.eot = self.encoder["<start_of_text>"], self.encoder["<end_of_text>"]
        self.context_length = context_length

    def _bpe(self, token: str) -> str:
        if token in self.cache:
            return self.cache[token]
        word = tuple(token[:-1]) + (token[-1] + "</w>",)
        pairs = _pairs(word)
        if not pairs:
            return token + "</w>"
        while True:
            bigram = min(pairs, key=lambda p: self.bpe_ranks.get(p, float("inf")))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new, i = [], 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                    new.extend(word[i:j])
                    i = j
                except ValueError:
                    new.extend(word[i:])
                    break
                if word[i] == first and i < len(word) - 1 and word[i + 1] == second:
                    new.append(first + second)
                    i += 2
                else:
                    new.append(word[i])
                    i += 1
            word = tuple(new)
            if len(word) == 1:
                break
            pairs = _pairs(word)
        out = " ".join(word)
        self.cache[token] = out
        return out

    def encode(self, text: str) -> list[int]:
        text = html.unescape(html.unescape(text)).strip()
        text = re.sub(r"\s+", " ", text).strip().lower()
        ids = []
        for tok in self.regex.findall(self.pat, text):
            tok = "".join(self.byte_encoder[b] for b in tok.encode("utf-8"))
            ids.extend(self.encoder[t] for t in self._bpe(tok).split(" "))
        return ids

    def __call__(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.context_length), np.int64)
        for i, t in enumerate(texts):
            ids = [self.sot] + self.encode(t)[: self.context_length - 2] + [self.eot]
            out[i, : len(ids)] = ids
        return out


def preprocess(img: Image.Image, size: int = 224) -> np.ndarray:
    """Same steps as open_clip: resize shorter side (bicubic), center crop, normalise."""
    img = img.convert("RGB")
    w, h = img.size
    s = size / min(w, h)
    img = img.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
    w, h = img.size
    left, top = int(round((w - size) / 2.0)), int(round((h - size) / 2.0))
    img = img.crop((left, top, left + size, top + size))
    x = (np.asarray(img, np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)


def _l2(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


class OnnxClip:
    name = "clip"

    def __init__(self, folder: str | Path):
        import onnxruntime as ort

        from .artifacts import large_file
        folder = Path(folder)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        # No memory pool kept between calls: each search frees its working memory, so a busy app stays well
        # inside Cloud Run's 2 GB instead of growing until it fails.
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        with large_file(folder, "clip_visual.onnx") as p:
            self.visual = ort.InferenceSession(str(p), opts, providers=["CPUExecutionProvider"])
        with large_file(folder, "clip_text.onnx") as p:
            self.text = ort.InferenceSession(str(p), opts, providers=["CPUExecutionProvider"])
        self.tokenizer = ClipTokenizer(folder / "bpe_simple_vocab_16e6.txt.gz")
        # One CLIP call at a time: the server has one CPU, so parallel calls are no faster, and each one needs its
        # own working memory (20 photo searches at once could otherwise push the server past its memory limit).
        self._lock = threading.Lock()

    def encode_images(self, images: list[Image.Image]) -> np.ndarray:
        x = np.stack([preprocess(im) for im in images]).astype(np.float32)
        with self._lock:
            out = self.visual.run(None, {"pixels": x})[0]
        return _l2(out)

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        tokens = self.tokenizer(texts)
        with self._lock:
            out = self.text.run(None, {"tokens": tokens})[0]
        return _l2(out)


def load_runtime(artifacts: Path, kind: str):
    if kind == "clip":
        try:
            return OnnxClip(artifacts)
        except FileNotFoundError as e:
            from .artifacts import is_remote
            if is_remote(artifacts):
                # In the cloud the dev encoder would answer every search with unrelated products. Stop instead,
                # so the deploy fails with this message rather than the app quietly getting worse.
                raise RuntimeError(f"the CLIP model could not be loaded from R2 ({e}); publish the model again "
                                   "(guide 11.4) and redeploy") from e
            print(f"CLIP not available ({e}); using the dev encoder")
    from ..features.encoders import DevEncoder
    return DevEncoder()
