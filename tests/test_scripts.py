"""The R2 upload script refuses a missing or empty folder instead of reporting 0 files uploaded."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "upload_r2.py"


def _upload_r2():
    spec = importlib.util.spec_from_file_location("upload_r2", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_upload_refuses_missing_or_empty_folder(tmp_path, monkeypatch):
    for k in ("R2_ENDPOINT", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY"):
        monkeypatch.setenv(k, "unused")          # never reached: the folder check comes first
    up = _upload_r2()
    with pytest.raises(SystemExit, match="folder not found"):
        up.upload_tree(tmp_path / "nope", "bucket", "test", "no-cache")
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit, match="folder is empty"):
        up.upload_tree(tmp_path / "empty", "bucket", "test", "no-cache")


def test_clean_dsn_handles_pasted_addresses():
    from psycopg.conninfo import conninfo_to_dict

    from fashionrec.dsn import clean_dsn
    url = "postgresql://u:pw@ep-x-pooler.c-1.us-east-1.aws.neon.tech/neondb?sslmode=require&channel_binding=require"
    for pasted in [url, " " + url, "\n" + url + "\r\n", "﻿" + url, "​" + url, f"'{url}'", f'"{url}"',
                   f"psql '{url}'", f" ' {url} ' "]:
        assert clean_dsn(pasted) == url, repr(pasted)
        assert conninfo_to_dict(clean_dsn(pasted))["host"].startswith("ep-x-pooler")
    assert clean_dsn(None) is None and clean_dsn("  ") is None


def test_clean_endpoint_drops_bucket_and_spaces():
    from fashionrec.dsn import clean_endpoint
    base = "https://abc123.r2.cloudflarestorage.com"
    for pasted in [base, base + "/", base + "/fashion-models", f" {base}\n", f'"{base}/fashion-images/"',
                   "abc123.r2.cloudflarestorage.com"]:
        assert clean_endpoint(pasted) == base, repr(pasted)
    assert clean_endpoint("http://127.0.0.1:9000/x") == "http://127.0.0.1:9000"
    assert clean_endpoint("") is None


def test_smoke_test_reports_what_is_wrong(monkeypatch):
    spec = importlib.util.spec_from_file_location("smoke_test", SCRIPT.parent / "smoke_test.py")
    st = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(st)
    monkeypatch.setattr(st.time, "sleep", lambda s: None)
    item = {"name": "Coat", "image": "010/0108775015.jpg", "has_image": True}
    cfg = {"n_items": 3, "encoder": "dev", "model_encoder": "clip", "image_base": "https://pub-x.r2.dev"}

    def fake(url, data=None, headers=None, timeout=90):
        if url.endswith("/health"):
            return 200, {"status": "ok"}
        if url.endswith("/api/config"):
            return 200, cfg
        if "/api/search/image" in url:
            return 500, {"detail": {"message": "Photo search failed.", "reason": "RuntimeError: boom"}}
        if "/api/search" in url:
            return 200, [item]
        return 404, b"not found"                                  # the picture
    monkeypatch.setattr(st, "call", fake)
    monkeypatch.setattr(st, "missing_pictures", lambda bucket, keys: [])           # all pictures are in R2
    errors, warnings = st.check("https://app")
    text = " ".join(errors)
    assert "runs the dev encoder" in text and "RuntimeError: boom" in text and "picture" not in text
    assert any("couldn't download" in w for w in warnings)        # a refused public download only warns (Dec 2026)
    monkeypatch.setattr(st, "missing_pictures", lambda bucket, keys: list(keys))
    errors, _ = st.check("https://app")
    assert any("None of the product pictures are in the fashion-images bucket" in e for e in errors)
