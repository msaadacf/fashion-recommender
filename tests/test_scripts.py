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
