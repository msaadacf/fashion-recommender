"""Check the live app after a deploy: it answers, uses the model's own encoder, text and photo search work, and
product pictures load. Standard library only, so it runs on GitHub's machine without installing anything.

    python scripts/smoke_test.py https://fashionrec-xxxx-uc.a.run.app

Exits with code 1 and plain messages (as GitHub ::error:: lines) when something is off.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
import uuid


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

    pics = [f"{cfg['image_base'].rstrip('/')}/{it['image']}" for it in items if it.get("has_image")][:12]
    if cfg["image_base"].startswith("http") and pics:
        bad = []
        for u in pics:
            c, _ = call(u, timeout=30)
            if c != 200:
                bad.append((c, u))
            time.sleep(0.2)
        print(f"product pictures: {len(pics) - len(bad)} of {len(pics)} load")
        if len(bad) == len(pics):
            errors.append(f"No product picture loads (first: HTTP {bad[0][0]} for {bad[0][1]}). Check IMAGE_BASE_URL "
                          "(guide 9.2) and that the fashion-images bucket has the pictures (guide 11.4).")
        elif bad:
            warnings.append(f"{len(bad)} of {len(pics)} product pictures didn't load (first: HTTP {bad[0][0]} for "
                            f"{bad[0][1]}).")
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
