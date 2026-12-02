"""Upload model artifacts and product thumbnails to Cloudflare R2 (S3 compatible).

    export R2_ENDPOINT=https://<account_id>.r2.cloudflarestorage.com
    export R2_ACCESS_KEY_ID=...  R2_SECRET_ACCESS_KEY=...
    python scripts/upload_r2.py artifacts --src /kaggle/working/artifacts --bucket fashion-models --prefix latest
    python scripts/upload_r2.py images    --src /tmp/work/thumbs --bucket fashion-images
    python scripts/upload_r2.py publish   --src artifacts --bucket fashion-models --version v3

`publish` uploads to <version>/ and only then rewrites the LATEST pointer, so a
server that starts mid-upload still gets a complete, consistent model version.

Files that already exist with the same size are skipped, so re-running is cheap.
"""
from __future__ import annotations

import argparse
import mimetypes
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3
from boto3.s3.transfer import TransferConfig

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from fashionrec.dsn import clean_endpoint  # noqa: E402


def client():
    for k in ("R2_ENDPOINT", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY"):
        if not os.environ.get(k):
            sys.exit(f"missing environment variable {k}")
    return boto3.client("s3", endpoint_url=clean_endpoint(os.environ["R2_ENDPOINT"]),
                        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"].strip(),
                        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"].strip(), region_name="auto")


def existing(s3, bucket: str, prefix: str) -> dict:
    out, token = {}, None
    while True:
        kw = {"Bucket": bucket, "Prefix": prefix}
        if token:
            kw["ContinuationToken"] = token
        r = s3.list_objects_v2(**kw)
        out.update({o["Key"]: o["Size"] for o in r.get("Contents", [])})
        if not r.get("IsTruncated"):
            return out
        token = r["NextContinuationToken"]


def upload_tree(src: Path, bucket: str, prefix: str, cache: str, workers: int = 32) -> None:
    # Stop with a clear message rather than "0 files": a wrong --src would otherwise look like a success.
    if not src.is_dir():
        sys.exit(f"folder not found: {src.resolve()} (check --src; the sample pictures come from .\\fr train)")
    files = [p for p in src.rglob("*") if p.is_file()]
    if not files:
        sys.exit(f"folder is empty: {src.resolve()} (check --src)")
    s3 = client()
    have = existing(s3, bucket, prefix)
    todo = []
    for p in files:
        key = f"{prefix.strip('/')}/{p.relative_to(src).as_posix()}".lstrip("/")
        if have.get(key) != p.stat().st_size:
            todo.append((p, key))
    print(f"{len(files):,} files, {len(todo):,} to upload to r2://{bucket}/{prefix}")
    cfg = TransferConfig(multipart_threshold=64 * 2**20, max_concurrency=8)
    t, done = time.time(), [0]

    def put(item):
        p, key = item
        ctype = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
        s3.upload_file(str(p), bucket, key, ExtraArgs={"ContentType": ctype, "CacheControl": cache}, Config=cfg)
        done[0] += 1
        if done[0] % 5000 == 0:
            print(f"  {done[0]:,}/{len(todo):,} ({time.time() - t:.0f}s)")

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(put, todo))
    print(f"uploaded {len(todo):,} files in {time.time() - t:.0f}s")


def prune(bucket: str, keep: int) -> None:
    """Delete all but the newest `keep` model versions (keeps R2 inside the free 10 GB)."""
    s3 = client()
    keys = existing(s3, bucket, "")
    versions = {}
    for k in keys:
        if "/" in k:
            versions.setdefault(k.split("/", 1)[0], []).append(k)
    latest = s3.get_object(Bucket=bucket, Key="LATEST")["Body"].read().decode().strip()
    newest_first = sorted(versions, key=lambda v: max(o["LastModified"] for o in s3.list_objects_v2(
        Bucket=bucket, Prefix=v + "/", MaxKeys=1000).get("Contents", [])), reverse=True)
    for v in newest_first[keep:]:
        if v == latest:
            continue
        for i in range(0, len(versions[v]), 1000):
            s3.delete_objects(Bucket=bucket, Delete={"Objects": [{"Key": k} for k in versions[v][i:i + 1000]]})
        print(f"pruned old version {v}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["artifacts", "images", "publish"])
    ap.add_argument("--src", required=True)
    ap.add_argument("--bucket", required=True)
    ap.add_argument("--prefix", default="")
    ap.add_argument("--version", help="for publish, e.g. v3 or a date")
    ap.add_argument("--keep", type=int, default=3, help="for publish: model versions to keep in the bucket")
    a = ap.parse_args()
    if a.kind == "publish":
        if not a.version:
            sys.exit("--version is required for publish")
        upload_tree(Path(a.src), a.bucket, a.version, "no-cache")
        client().put_object(Bucket=a.bucket, Key="LATEST", Body=a.version.encode(), ContentType="text/plain")
        print(f"LATEST -> {a.version}")
        prune(a.bucket, a.keep)
        return
    cache = "public, max-age=31536000, immutable" if a.kind == "images" else "no-cache"
    upload_tree(Path(a.src), a.bucket, a.prefix, cache)


if __name__ == "__main__":
    main()
