"""Fetch model artifacts at startup.

ARTIFACTS_URI=/path/to/artifacts               use a local folder (dev)
ARTIFACTS_URI=s3://bucket/prefix               download from Cloudflare R2 (S3 API) into ARTIFACTS_CACHE
ARTIFACTS_URI=s3://bucket/LATEST               read the version written by `upload_r2.py publish`
                                               (e.g. "v7") and download s3://bucket/v7/
    needs R2_ENDPOINT, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY
"""
from __future__ import annotations

import ctypes
import gc
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from ..dsn import clean_endpoint

SERVING_FILES = ["manifest.json", "metrics.json", "items.parquet", "img_emb.npy", "txt_emb.npy", "item_tt.npy",
                 "popular.npy", "user_tower.onnx", "clip_visual.onnx", "clip_text.onnx",
                 "bpe_simple_vocab_16e6.txt.gz"]
LOCAL_ONLY = ["customers.parquet", "history.parquet", "recs.parquet", "user_tt.npy"]   # in Postgres in prod
# Fetched one at a time, just before loading, and deleted right after (see large_file).
LARGE = ["clip_visual.onnx", "clip_text.onnx", "img_emb.npy", "txt_emb.npy", "item_tt.npy"]
_REMOTE: dict[str, tuple] = {}     # local folder -> (s3 client, bucket, prefix) for folders that mirror R2


def r2_client():
    import boto3
    from botocore.config import Config
    return boto3.client("s3", endpoint_url=clean_endpoint(os.environ["R2_ENDPOINT"]),
                        config=Config(max_pool_connections=32),
                        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"].strip(),
                        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"].strip(), region_name="auto")


def is_remote(folder: Path) -> bool:
    """True when the folder mirrors a model in R2 (the cloud), False for a local folder (laptop, tests)."""
    return str(Path(folder)) in _REMOTE


def _download(s3, bucket: str, key: str, dest: Path, tries: int = 4) -> None:
    """Download one file, trying again after a short wait: one network hiccup must not cost the app a model file."""
    for attempt in range(1, tries + 1):
        try:
            s3.download_file(bucket, key, str(dest))
            return
        except Exception as e:
            code = getattr(e, "response", {}).get("Error", {}).get("Code", "")
            if attempt == tries or code in ("404", "NoSuchKey", "NoSuchBucket", "403", "AccessDenied"):
                raise
            print(f"{key}: download failed ({e}); trying again")
            time.sleep(2 * attempt)


def resolve_artifacts() -> Path:
    """Local folder with the model. From R2 only the small files are downloaded here; large_file fetches the rest."""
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
    prefix = prefix.strip("/")
    files = SERVING_FILES + ([] if os.environ.get("DATABASE_URL", "").strip() else LOCAL_ONLY)
    t = time.time()

    def get(name):
        try:
            _download(s3, bucket, f"{prefix}/{name}".lstrip("/"), dest / name)
        except Exception as e:   # optional files (e.g. CLIP for dev artifacts) may be missing
            print(f"artifact {name} not downloaded: {e}")

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(get, [f for f in files if f not in LARGE]))
    _REMOTE[str(dest)] = (s3, bucket, prefix)
    print(f"small artifacts ready in {time.time() - t:.1f}s")
    return dest


@contextmanager
def large_file(folder: Path, name: str):
    """Yield the path of one large model file, ready to load.

    For a model from R2 the file is downloaded just before and deleted right after loading. Cloud Run's disk is
    memory, so a file kept next to its loaded copy counts twice: with the full H&M model that came to 2.4 GB and the
    app could not start in 2 GB. Local folders (the laptop, tests) are only read, never changed.
    """
    path = Path(folder) / name
    remote = _REMOTE.get(str(Path(folder)))
    if remote:
        s3, bucket, prefix = remote
        t = time.time()
        try:
            _download(s3, bucket, f"{prefix}/{name}".lstrip("/"), path)
            print(f"{name}: {path.stat().st_size / 1e6:.0f} MB in {time.time() - t:.1f}s")
        except Exception as e:
            print(f"artifact {name} not downloaded: {e}")
    if not path.exists():
        raise FileNotFoundError(f"model file missing: {path}")
    try:
        yield path
    finally:
        if remote:
            path.unlink(missing_ok=True)
        release_memory()


def release_memory() -> None:
    """Hand memory freed after loading back to the system (glibc keeps it otherwise; about 180 MB per CLIP model)."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):   # not Linux/glibc: nothing to do
        pass


def peak_memory_mb() -> float | None:
    try:
        import resource
    except ImportError:                 # Windows
        return None
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
