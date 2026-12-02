"""Fetch model artifacts at startup.

ARTIFACTS_URI=/path/to/artifacts               use a local folder (dev)
ARTIFACTS_URI=s3://bucket/prefix               download from Cloudflare R2 (S3 API) into ARTIFACTS_CACHE
ARTIFACTS_URI=s3://bucket/LATEST               read the version written by `upload_r2.py publish`
                                               (e.g. "v7") and download s3://bucket/v7/
    needs R2_ENDPOINT, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY
"""
from __future__ import annotations

import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..dsn import clean_endpoint

SERVING_FILES = ["manifest.json", "metrics.json", "items.parquet", "img_emb.npy", "txt_emb.npy", "item_tt.npy",
                 "popular.npy", "user_tower.onnx", "clip_visual.onnx", "clip_text.onnx",
                 "bpe_simple_vocab_16e6.txt.gz"]
LOCAL_ONLY = ["customers.parquet", "history.parquet", "recs.parquet", "user_tt.npy"]   # in Postgres in prod


def r2_client():
    import boto3
    from botocore.config import Config
    return boto3.client("s3", endpoint_url=clean_endpoint(os.environ["R2_ENDPOINT"]),
                        config=Config(max_pool_connections=32),
                        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"].strip(),
                        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"].strip(), region_name="auto")


def resolve_artifacts() -> Path:
    uri = os.environ.get("ARTIFACTS_URI", "artifacts/sample")
    if not uri.startswith("s3://"):
        return Path(uri)
    bucket, _, prefix = uri[5:].partition("/")
    dest = Path(os.environ.get("ARTIFACTS_CACHE", Path(tempfile.gettempdir()) / "fashionrec-artifacts"))
    dest.mkdir(parents=True, exist_ok=True)
    s3 = r2_client()
    if prefix.endswith("LATEST"):
        prefix = s3.get_object(Bucket=bucket, Key=prefix)["Body"].read().decode().strip()
        print(f"LATEST points to {prefix}")
        dest = dest / prefix
        dest.mkdir(parents=True, exist_ok=True)
    files = SERVING_FILES + ([] if os.environ.get("DATABASE_URL", "").strip() else LOCAL_ONLY)
    t = time.time()

    def get(name):
        target = dest / name
        if target.exists():
            return
        try:
            s3.download_file(bucket, f"{prefix.rstrip('/')}/{name}".lstrip("/"), str(target))
        except Exception as e:   # optional files (e.g. CLIP for dev artifacts) may be missing
            print(f"artifact {name} not downloaded: {e}")

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(get, files))
    print(f"artifacts ready in {time.time() - t:.1f}s")
    return dest
