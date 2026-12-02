"""Check the published model before deploying, so a deploy can't fail later with a vague "container failed to start".

    ARTIFACTS_URI=s3://fashion-models/LATEST R2_ENDPOINT=... R2_ACCESS_KEY_ID=... R2_SECRET_ACCESS_KEY=... \
        python scripts/check_model.py --memory-mb 2048

Checks that the model the app will load exists in R2 with every file it needs, and that it fits in Cloud Run's
memory (the API's peak at startup is about 650 MB plus the size of its large model files; measured with the
full H&M model: 826 MB of files, 1,471 MB peak). Exits with code 1 and a plain message when something is off.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from fashionrec.dsn import clean_endpoint  # noqa: E402
from fashionrec.serving.artifacts import LARGE, SERVING_FILES  # noqa: E402

BASE_MB = 700          # Python, libraries, item table and the brief extra while one file loads (measured ~650)
HEADROOM = 0.85        # stay under 85% of the limit: requests need working memory too
CLIP_FILES = {"clip_visual.onnx", "clip_text.onnx", "bpe_simple_vocab_16e6.txt.gz"}


def needed_mb(sizes: dict[str, int]) -> float:
    return BASE_MB + sum(sizes.get(f, 0) for f in LARGE) / 2**20


def check(s3, uri: str, memory_mb: int) -> list[str]:
    """Return the problems found (empty when the model is ready to serve)."""
    if not uri.startswith("s3://"):
        return [f"ARTIFACTS_URI must look like s3://fashion-models/LATEST, not {uri!r} (guide 9.2)"]
    bucket, _, prefix = uri[5:].partition("/")
    try:
        if prefix.endswith("LATEST"):
            version = s3.get_object(Bucket=bucket, Key=prefix)["Body"].read().decode().strip()
            print(f"LATEST points to {version}")
            prefix = version
        prefix = prefix.strip("/")
        sizes, token = {}, None
        while True:
            kw = {"Bucket": bucket, "Prefix": f"{prefix}/"}
            if token:
                kw["ContinuationToken"] = token
            r = s3.list_objects_v2(**kw)
            sizes.update({o["Key"].rsplit("/", 1)[-1]: o["Size"] for o in r.get("Contents", [])})
            if not r.get("IsTruncated"):
                break
            token = r["NextContinuationToken"]
        manifest = json.loads(s3.get_object(Bucket=bucket, Key=f"{prefix}/manifest.json")["Body"].read())
    except Exception as e:
        code = getattr(e, "response", {}).get("Error", {}).get("Code", type(e).__name__)
        if code in ("NoSuchKey", "404"):
            return [f"No published model at {uri}. Finish the Kaggle training run with publishing (guide Part 7), "
                    "or publish by hand (guide 11.4), then deploy again."]
        if code == "NoSuchBucket":
            return [f"There is no R2 bucket called {bucket}. Check the ARTIFACTS_URI variable (guide 9.2)."]
        return [f"Couldn't read the model from R2 ({code}: {e}). Check the R2_ENDPOINT variable (guide 9.2) and the "
                "R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY secrets (guide 9.1)."]

    problems = []
    need = [f for f in SERVING_FILES if manifest.get("encoder") == "clip" or f not in CLIP_FILES]
    missing = [f for f in need if f not in sizes]
    if missing:
        problems.append(f"The model {prefix} is incomplete; missing {', '.join(missing)}. Publish it again "
                        "(guide Part 7 or 11.4).")
    mb = needed_mb(sizes)
    print(f"model {prefix}: {manifest.get('n_items')} items, encoder {manifest.get('encoder')}, large files "
          f"{sum(sizes.get(f, 0) for f in LARGE) / 2**20:.0f} MB, app needs about {mb:.0f} MB of {memory_mb} MB")
    if mb > HEADROOM * memory_mb:
        problems.append(f"The app would need about {mb:.0f} MB at startup, too close to Cloud Run's {memory_mb} MB. "
                        "At the top of .github/workflows/deploy.yml raise MEMORY (for example to 4Gi) and MEMORY_MB "
                        "to match.")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--memory-mb", type=int, default=2048)
    a = ap.parse_args()
    unset = [k for k in ("ARTIFACTS_URI", "R2_ENDPOINT", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY")
             if not os.environ.get(k, "").strip()]
    if unset:
        sys.exit(f"Not set in GitHub: {', '.join(unset)}. ARTIFACTS_URI and R2_ENDPOINT are variables (guide 9.2), "
                 "the R2 keys are secrets (guide 9.1).")
    import boto3
    s3 = boto3.client("s3", endpoint_url=clean_endpoint(os.environ["R2_ENDPOINT"]), region_name="auto",
                      aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"].strip(),
                      aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"].strip())
    problems = check(s3, os.environ["ARTIFACTS_URI"].strip(), a.memory_mb)
    for p in problems:
        print(f"::error::{p}")
    if problems:
        sys.exit(1)
    print("model ready to serve")


if __name__ == "__main__":
    main()
