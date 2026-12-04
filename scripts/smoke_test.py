"""Check the live app after a deploy: it answers, uses the model's own encoder, text and photo search work, and
the product pictures it shows are in the pictures bucket.

    python scripts/smoke_test.py https://fashionrec-xxxx-uc.a.run.app

Pictures are checked in R2 itself (boto3 and the R2_* variables, as in the deploy workflow), because Cloudflare's
r2.dev address often refuses downloads from data centres such as GitHub's (HTTP 403) while serving browsers fine.
A refused public download is only a warning. Exits with code 1 and plain ::error:: lines when something is off.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

BROWSER = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                         "Chrome/131.0 Safari/537.36", "Accept": "image/avif,image/webp,image/*,*/*;q=0.8"}


def call(url: str, data: bytes | None = None, headers: dict | None = None, timeout: int = 90):
    req = urllib.request.Request(url, data=data, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read()
            return r.status, (json.loads(body) if "json" in r.headers.get("content-type", "") else body)
    except urllib.error.HTTPError as e:
        body = e.read()
        try:
            return e.code, json.loads(body)
        except ValueError:
            return e.code, body[:300]
    except Exception as e:                       # timeout, connection refused, DNS
        return 0, f"{type(e).__name__}: {e}"


def test_photo() -> bytes:
    """A 64 x 96 red picture in PPM format (Pillow reads it; no Pillow needed here)."""
    return b"P6 64 96 255\n" + bytes([200, 30, 40]) * (64 * 96)


def multipart(field: str, filename: str, data: bytes) -> tuple[bytes, str]:
    b = uuid.uuid4().hex
    body = (f"--{b}\r\nContent-Disposition: form-data; name=\"{field}\"; filename=\"{filename}\"\r\n"
            "Content-Type: application/octet-stream\r\n\r\n").encode() + data + f"\r\n--{b}--\r\n".encode()
    return body, f"multipart/form-data; boundary={b}"


def missing_pictures(bucket: str, keys: list[str]) -> list[str] | None:
    """The keys not in the bucket, asked of R2 with the deploy's keys; None when boto3 or the R2 settings are absent."""
    env = {k: os.environ.get(k, "").strip() for k in ("R2_ENDPOINT", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY")}
    if not all(env.values()):
        return None
    try:
        import boto3
    except ImportError:
        return None
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    from fashionrec.dsn import clean_endpoint
    s3 = boto3.client("s3", endpoint_url=clean_endpoint(env["R2_ENDPOINT"]), region_name="auto",
                      aws_access_key_id=env["R2_ACCESS_KEY_ID"], aws_secret_access_key=env["R2_SECRET_ACCESS_KEY"])
    missing = []
    for k in keys:
        try:
            s3.head_object(Bucket=bucket, Key=k)
        except Exception as e:
            if getattr(e, "response", {}).get("Error", {}).get("Code") not in ("404", "NoSuchKey", "NotFound"):
                raise
            missing.append(k)
    return missing


def why(body) -> str:
    if isinstance(body, dict) and isinstance(body.get("detail"), dict):
        d = body["detail"]
        return f"{d.get('message')} Reason: {d.get('reason')}"
    return str(body.get("detail") if isinstance(body, dict) else body)[:300]


def check(base: str) -> tuple[list[str], list[str]]:
    errors, warnings = [], []
    base = base.rstrip("/")
    for _ in range(9):                            # the first start downloads the model: allow up to 3 minutes
        code, _body = call(f"{base}/health", timeout=60)
        if code == 200:
            break
        time.sleep(20)
    else:
        return [f"The app doesn't answer at {base}/health. Open the Cloud Run logs (guide 11.3)."], warnings

    code, cfg = call(f"{base}/api/config")
    if code != 200:
        return [f"/api/config answered {code}: {why(cfg)}"], warnings
    print(f"app: {cfg['n_items']:,} items, encoder {cfg['encoder']}")
    if cfg.get("model_encoder") and cfg["encoder"] != cfg["model_encoder"]:
        errors.append(f"The app runs the {cfg['encoder']} encoder but the model was trained with "
                      f"{cfg['model_encoder']}, so searches would return unrelated products.")

    code, items = call(f"{base}/api/search?q=black%20wool%20coat&k=12")
    if code != 200 or not isinstance(items, list) or not items:
        errors.append(f"Text search failed ({code}): {why(items)}")
        items = []
    else:
        print(f"text search: {len(items)} results, first: {items[0]['name']}")

    body, ctype = multipart("file", "test.ppm", test_photo())
    code, res = call(f"{base}/api/search/image?k=12", data=body, headers={"Content-Type": ctype})
    if code != 200 or not isinstance(res, list) or not res:
        errors.append(f"Photo search failed ({code}): {why(res)}")
    else:
        print(f"photo search: {len(res)} results")
        items += res

    keys = [it["image"] for it in items if it.get("has_image")][:12]
    bucket = os.environ.get("IMAGES_BUCKET", "fashion-images")
    if keys:
        try:
            missing = missing_pictures(bucket, keys)
        except Exception as e:
            warnings.append(f"Couldn't look for the pictures in the {bucket} bucket ({type(e).__name__}: {e}).")
            missing = None
        if missing is not None:
            print(f"product pictures in the {bucket} bucket: {len(keys) - len(missing)} of {len(keys)}")
            if len(missing) == len(keys):
                errors.append(f"None of the product pictures are in the {bucket} bucket (for example {missing[0]}). "
                              "Run the Kaggle notebook again with PUBLISH = True: it uploads only what's missing.")
            elif missing:
                warnings.append(f"{len(missing)} of {len(keys)} product pictures are missing from the {bucket} "
                                f"bucket (for example {missing[0]}).")
        pic_base = cfg["image_base"].rstrip("/")
        if pic_base.startswith("http"):
            url = f"{pic_base}/{keys[0]}"
            code, _ = call(url, headers=BROWSER, timeout=30)
            if code == 200:
                print(f"public picture address works: {url}")
            else:
                warnings.append(f"GitHub's machine couldn't download {url} (HTTP {code}). Cloudflare often refuses "
                                "data centres; open that address in your browser: if the picture shows, all is well.")
    return errors, warnings


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: python scripts/smoke_test.py <app address>")
    errors, warnings = check(sys.argv[1])
    for w in warnings:
        print(f"::warning::{w}")
    for e in errors:
        print(f"::error::{e}")
    if errors:
        sys.exit(1)
    print("the live app works")


if __name__ == "__main__":
    main()
