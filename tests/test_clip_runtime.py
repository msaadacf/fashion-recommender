"""The API's dependency-free CLIP tokenizer must match open_clip exactly."""
from pathlib import Path

import pytest

open_clip = pytest.importorskip("open_clip")

from fashionrec.serving.clip_runtime import ClipTokenizer


def test_tokenizer_matches_open_clip():
    vocab = Path(open_clip.__file__).parent / "bpe_simple_vocab_16e6.txt.gz"
    mine = ClipTokenizer(vocab)
    ref = open_clip.get_tokenizer("ViT-B-32")
    texts = ["Relaxed-fit hoodie in soft sweatshirt fabric!", "5-pocket jeans, slim fit", "Café crème blouse",
             "a " * 100]
    assert (mine(texts) == ref(texts).numpy()).all()
