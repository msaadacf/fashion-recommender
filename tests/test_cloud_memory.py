"""The app must start inside Cloud Run's memory, where the disk is memory too.

With the full H&M model (826 MB of large files) the old startup kept every file on disk next to its loaded copy and
peaked at 2.4 GB, so Cloud Run's 2 GB container was killed before it could answer ("failed to start and listen on
the port"). These tests pin down what fixed it, and the pre-deploy check that catches a model that won't fit.
"""
from __future__ import annotations

import importlib.util
import json
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

from fashionrec.serving import artifacts as art
from fashionrec.serving.artifacts import LARGE, SERVING_FILES

ROOT = Path(__file__).resolve().parent.parent
MB = 2**20


def test_model_from_r2_keeps_one_large_file_on_disk_at_a_time(artifacts, fake_r2, tmp_path, monkeypatch):
    from fashionrec.serving.clip_runtime import load_runtime
    from fashionrec.serving.store import LocalStore, open_store

    folder = artifacts[0] / "artifacts"
    r2 = fake_r2({"LATEST": b"v9\n", **{f"v9/{p.name}": p.read_bytes() for p in folder.iterdir() if p.is_file()}})
    monkeypatch.setattr(art, "r2_client", lambda: r2)
    monkeypatch.setattr(art, "_REMOTE", {})
    monkeypatch.setenv("ARTIFACTS_URI", "s3://fashion-models/LATEST")
    monkeypatch.setenv("ARTIFACTS_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("DATABASE_URL", raising=False)

    local = art.resolve_artifacts()
    assert local == tmp_path / "cache" / "v9"
    assert (local / "manifest.json").exists() and not any((local / f).exists() for f in LARGE)

    load_runtime(local, "dev")
    store = open_store(local)
    large = [(name, others) for name, others in r2.downloads if name in LARGE]
    assert sorted(n for n, _ in large) == ["img_emb.npy", "item_tt.npy", "txt_emb.npy"]
    assert all(others == [] for _, others in large), large          # never two large files on disk at once
    assert not any((local / f).exists() for f in LARGE)                # and none left behind after loading

    ref = LocalStore(folder)                                           # same model read from a local folder
    assert np.array_equal(store.img, ref.img) and np.array_equal(store.txt, ref.txt)
    assert np.array_equal(store.item_tt, ref.item_tt)
    assert all((folder / f).exists() for f in ("img_emb.npy", "txt_emb.npy", "item_tt.npy")), \
        "a local model folder must never be changed"


def _tiny_clip() -> dict:
    """Stand-ins for the two CLIP ONNX files and the tokenizer vocabulary, with the real input names."""
    import gzip

    import onnx
    from onnx import TensorProto
    from onnx import helper as h

    def model(inp, elem, shape, nodes, out_shape):
        graph = h.make_graph(nodes, "g", [h.make_tensor_value_info(inp, elem, shape)],
                             [h.make_tensor_value_info("out", TensorProto.FLOAT, out_shape)])
        return h.make_model(graph, opset_imports=[h.make_opsetid("", 17)]).SerializeToString()

    pool = [h.make_node("GlobalAveragePool", ["pixels"], ["p"]), h.make_node("Flatten", ["p"], ["out"])]
    visual = model("pixels", TensorProto.FLOAT, ["n", 3, 224, 224], pool, ["n", 3])
    cast = [h.make_node("Cast", ["tokens"], ["out"], to=TensorProto.FLOAT)]
    text = model("tokens", TensorProto.INT64, ["n", 77], cast, ["n", 77])
    for m in (visual, text):
        onnx.checker.check_model(onnx.load_from_string(m))
    return {"clip_visual.onnx": visual, "clip_text.onnx": text,
            "bpe_simple_vocab_16e6.txt.gz": gzip.compress(b"#version: 0.2\nr e\nre d</w>\n")}


def test_clip_from_r2_loads_one_model_at_a_time(fake_r2, tmp_path, monkeypatch):
    from PIL import Image

    from fashionrec.serving.clip_runtime import load_runtime
    r2 = fake_r2({f"v2/{name}": data for name, data in _tiny_clip().items()} | {"v2/manifest.json": b"{}"})
    monkeypatch.setattr(art, "r2_client", lambda: r2)
    monkeypatch.setattr(art, "_REMOTE", {})
    monkeypatch.setenv("ARTIFACTS_URI", "s3://fashion-models/v2")
    monkeypatch.setenv("ARTIFACTS_CACHE", str(tmp_path / "cache"))
    local = art.resolve_artifacts()
    enc = load_runtime(local, "clip")
    assert enc.name == "clip"
    assert [(n, o) for n, o in r2.downloads if n in LARGE] == [("clip_visual.onnx", []), ("clip_text.onnx", [])]
    assert not any((local / f).exists() for f in LARGE)
    img = enc.encode_images([Image.new("RGB", (60, 90), (200, 30, 30))])
    txt = enc.encode_texts(["red dress"])
    np.testing.assert_allclose(np.linalg.norm(img, axis=1), 1, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(txt, axis=1), 1, atol=1e-5)


def test_missing_clip_in_the_cloud_stops_instead_of_using_the_dev_encoder(fake_r2, tmp_path, monkeypatch):
    from fashionrec.serving.clip_runtime import load_runtime
    r2 = fake_r2({"v1/manifest.json": b"{}"})
    monkeypatch.setattr(art, "r2_client", lambda: r2)
    monkeypatch.setattr(art, "_REMOTE", {})
    monkeypatch.setenv("ARTIFACTS_URI", "s3://fashion-models/v1")
    monkeypatch.setenv("ARTIFACTS_CACHE", str(tmp_path / "cache"))
    local = art.resolve_artifacts()
    with pytest.raises(RuntimeError, match="CLIP model could not be loaded from R2"):
        load_runtime(local, "clip")
    assert load_runtime(tmp_path / "laptop-folder", "clip").name == "dev"     # on the laptop the fallback stays


def test_downloads_are_retried_after_a_hiccup(fake_r2, tmp_path, monkeypatch):
    r2 = fake_r2({"v1/a.npy": b"data"})
    real, fails = r2.download_file, [2]

    def flaky(bucket, key, filename):
        if fails[0]:
            fails[0] -= 1
            raise ConnectionError("connection reset")
        real(bucket, key, filename)
    r2.download_file = flaky
    monkeypatch.setattr(art.time, "sleep", lambda s: None)
    art._download(r2, "fashion-models", "v1/a.npy", tmp_path / "a.npy")
    assert (tmp_path / "a.npy").read_bytes() == b"data"
    with pytest.raises(Exception, match="NoSuchKey"):                        # a missing file isn't retried
        art._download(r2, "fashion-models", "v1/missing.npy", tmp_path / "m.npy")


def test_vectors_are_normalised_without_a_second_full_size_copy():
    from fashionrec.serving.store import _unit_rows
    x = np.random.default_rng(0).normal(size=(20_000, 512)).astype(np.float32)     # 40 MB
    expected = x / np.linalg.norm(x, axis=1, keepdims=True)
    tracemalloc.start()
    y = _unit_rows(x)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert y is x and peak < x.nbytes / 20, f"normalising allocated {peak / MB:.0f} MB"
    np.testing.assert_allclose(y, expected, rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------- scripts/check_model.py, run before each deploy

def _check_model():
    spec = importlib.util.spec_from_file_location("check_model", ROOT / "scripts" / "check_model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FULL_SIZES = {"clip_visual.onnx": 352 * MB, "clip_text.onnx": 255 * MB, "img_emb.npy": 103 * MB,
              "txt_emb.npy": 103 * MB, "item_tt.npy": 13 * MB}                   # the full H&M model


def _published(encoder="clip", drop=()):
    files = {f: FULL_SIZES.get(f, b"x") for f in SERVING_FILES if f not in drop}
    files["manifest.json"] = json.dumps({"encoder": encoder, "n_items": 105542}).encode()
    return {"LATEST": b"v4", **{f"v4/{f}": v for f, v in files.items()}, "v3/old.npy": b"x"}


def test_check_model_passes_the_full_model_in_2gb(fake_r2, capsys):
    cm = _check_model()
    assert cm.check(fake_r2(_published()), "s3://fashion-models/LATEST", 2048) == []
    assert "app needs about 1526 MB of 2048 MB" in capsys.readouterr().out
    assert 1400 < cm.needed_mb(FULL_SIZES) < 1600         # measured peak with the full model: 1471 MB


@pytest.mark.parametrize("objects, uri, memory, expected", [
    (_published(), "s3://fashion-models/LATEST", 1024, "too close to Cloud Run's 1024 MB"),
    (_published(drop=["clip_text.onnx"]), "s3://fashion-models/LATEST", 2048, "missing clip_text.onnx"),
    ({}, "s3://fashion-models/LATEST", 2048, "No published model"),
    (_published(), "s3://fashion-model/LATEST", 2048, "no R2 bucket called fashion-model"),
    (_published(), "fashion-models/LATEST", 2048, "must look like s3://"),
])
def test_check_model_explains_what_would_stop_the_app(fake_r2, objects, uri, memory, expected):
    problems = _check_model().check(fake_r2(objects), uri, memory)
    assert len(problems) == 1 and expected in problems[0], problems


def test_check_model_needs_no_clip_files_for_a_dev_model(fake_r2):
    objects = _published(encoder="dev", drop=["clip_visual.onnx", "clip_text.onnx", "bpe_simple_vocab_16e6.txt.gz"])
    assert _check_model().check(fake_r2(objects), "s3://fashion-models/LATEST", 2048) == []


def test_check_model_names_unset_github_settings(monkeypatch):
    for k in ("ARTIFACTS_URI", "R2_ENDPOINT", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY"):
        monkeypatch.setenv(k, "")
    monkeypatch.setattr("sys.argv", ["check_model.py"])
    with pytest.raises(SystemExit, match="Not set in GitHub: ARTIFACTS_URI, R2_ENDPOINT"):
        _check_model().main()
