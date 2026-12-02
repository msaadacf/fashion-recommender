"""Checks at the start of the Kaggle run, so a wrong setting stops it in minutes instead of hours later.

    python -m fashionrec.preflight --config configs/full.yaml
    python -m fashionrec.preflight --config configs/full.yaml --publish --buckets fashion-models fashion-images

It checks that the H&M data and pictures are attached (wherever Kaggle mounts them) and that a GPU is on.
With --publish it also checks that the four secrets are there, that Neon accepts DATABASE_URL and has
pgvector, and that the R2 keys can write to each bucket. It lists every problem with what to do, then
exits with code 1. It never prints a secret.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys

from .config import load_config
from .dsn import clean_dsn, clean_endpoint

SECRETS = ("R2_ENDPOINT", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "DATABASE_URL")
NOT_PUBLISHING = ("Set PUBLISH = False in the notebook's settings cell to train without publishing; "
                  "then publish by hand afterwards (guide Part 11.4).")


class Problem(Exception):
    """A setting the person has to fix; the message says how."""


def check_data(cfg) -> str:
    try:
        raw = cfg.raw
    except FileNotFoundError as e:
        raise Problem(str(e)) from None
    images = raw / "images"
    folders = [p for p in images.iterdir() if p.is_dir()] if images.is_dir() else []
    if not folders:
        raise Problem(f"The data at {raw} has no images folder with product pictures, so the app would have "
                      "no photos. Remove the competition from Input and add it again (guide Part 7.1 step 5).")
    gb = (raw / "transactions_train.csv").stat().st_size / 1e9
    return f"H&M data at {raw} (transactions {gb:.1f} GB, {len(folders)} picture folders)"


def check_gpu(cfg) -> str:
    if cfg.device == "cpu":
        return "GPU not needed (config says device: cpu)"
    import torch
    if not torch.cuda.is_available():
        raise Problem("No GPU. In the notebook editor's right-hand panel, Session options > Accelerator > "
                      "GPU T4 x2 (or the top menu Settings > Accelerator). Kaggle only offers a GPU after "
                      "phone verification (guide Part 4 step 2).")
    p = torch.cuda.get_device_properties(0)
    return f"GPU {p.name}, {p.total_memory / 2**30:.0f} GB, {torch.cuda.device_count()} device(s)"


def check_disk(cfg) -> str:
    out = []
    for label, path in (("work", cfg.work), ("output", cfg.artifacts)):
        path.mkdir(parents=True, exist_ok=True)
        out.append(f"{label} {shutil.disk_usage(path).free / 1e9:.0f} GB free")
    return "disk: " + ", ".join(out)


def check_secrets(env=os.environ) -> str:
    missing = [k for k in SECRETS if not (env.get(k) or "").strip()]
    if missing:
        raise Problem(f"Kaggle secret(s) not attached to this notebook: {', '.join(missing)}. In the notebook "
                      "editor: Add-ons > Secrets, add each one and tick its box so it is attached to this "
                      f"notebook (guide Part 7.1 step 6). {NOT_PUBLISHING}")
    return "all four secrets are attached"


def _first_line(e: Exception) -> str:
    return next((ln.strip() for ln in str(e).splitlines() if ln.strip()), type(e).__name__)


def check_postgres(dsn: str | None) -> str:
    import psycopg
    dsn = clean_dsn(dsn)
    if not dsn or not dsn.startswith(("postgresql://", "postgres://")):
        raise Problem("The DATABASE_URL secret doesn't look like a database address: it must start with "
                      "postgresql:// (copy it from Neon's Connect button, guide Part 6.1).")
    try:
        with psycopg.connect(dsn, connect_timeout=30) as conn:
            server = conn.execute("SHOW server_version").fetchone()[0].split()[0]
            vector = conn.execute("SELECT count(*) FROM pg_available_extensions WHERE name = 'vector'").fetchone()[0]
    except psycopg.Error as e:
        msg = str(e)
        if "password authentication failed" in msg:
            hint = ("Neon rejected the password. If you reset it, copy the new address from Neon's Connect "
                    "button and replace the Kaggle secret DATABASE_URL with it (Add-ons > Secrets).")
        elif "translate host name" in msg or "Name or service not known" in msg or "nodename" in msg:
            hint = ("The host name in DATABASE_URL wasn't found. Copy the address again from Neon's Connect "
                    "button; also check Internet is On for this notebook.")
        elif "timeout" in msg.lower() or "timed out" in msg.lower():
            hint = "Neon didn't answer within 30 seconds. Check Internet is On for this notebook, then try again."
        elif "does not exist" in msg:
            hint = "The database or user in DATABASE_URL doesn't exist. Copy the address again from Neon's Connect button."
        else:
            hint = "Copy the address again from Neon's Connect button and replace the Kaggle secret DATABASE_URL."
        raise Problem(f"Can't connect to Neon: {_first_line(e)}\n{hint} {NOT_PUBLISHING}") from None
    if not vector:
        raise Problem(f"Neon (PostgreSQL {server}) has no pgvector extension available. Use a Neon project, "
                      "which includes it (guide Part 6.1).")
    return f"Neon: connected (PostgreSQL {server}), pgvector available"


def check_r2(buckets: list[str], env=os.environ) -> str:
    import boto3
    from botocore.config import Config
    from botocore.exceptions import BotoCoreError, ClientError
    endpoint = clean_endpoint(env.get("R2_ENDPOINT"))
    if not endpoint or not endpoint.startswith(("https://", "http://")):
        raise Problem("The R2_ENDPOINT secret must look like https://<ACCOUNT_ID>.r2.cloudflarestorage.com (guide 5.2).")
    s3 = boto3.client("s3", endpoint_url=endpoint, region_name="auto",
                      aws_access_key_id=env["R2_ACCESS_KEY_ID"].strip(),
                      aws_secret_access_key=env["R2_SECRET_ACCESS_KEY"].strip(),
                      config=Config(connect_timeout=20, read_timeout=30, retries={"max_attempts": 2}))
    for b in buckets:
        try:
            s3.list_objects_v2(Bucket=b, MaxKeys=1)
            s3.put_object(Bucket=b, Key=".preflight-check", Body=b"ok")
            s3.delete_object(Bucket=b, Key=".preflight-check")
        except ClientError as e:
            code = e.response.get("Error", {}).get("Code", "")
            if code == "NoSuchBucket":
                hint = (f"There is no bucket called {b}. Create it in Cloudflare (guide 5.1), or fix the bucket "
                        "names in the notebook's settings cell.")
            elif code in ("InvalidAccessKeyId", "SignatureDoesNotMatch", "InvalidArgument", "Unauthorized"):
                hint = ("R2 rejected the keys. Check the R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY secrets "
                        "(guide 5.2); they must be the S3 keys shown when the token was created.")
            elif code in ("AccessDenied", "403", "Forbidden"):
                hint = (f"The R2 token isn't allowed to write to {b}. Make a token with Object Read & Write "
                        "on both buckets (guide 5.2) and update the two key secrets.")
            else:
                hint = "Check the three R2 secrets against guide 5.2."
            raise Problem(f"R2 bucket {b}: {code or _first_line(e)}. {hint} {NOT_PUBLISHING}") from None
        except BotoCoreError as e:
            raise Problem(f"Can't reach R2 at {endpoint}: {_first_line(e)}. Check the R2_ENDPOINT secret "
                          f"(guide 5.2) and that Internet is On. {NOT_PUBLISHING}") from None
    return f"R2: can write to {', '.join(buckets)}"


def run_checks(cfg, publish: bool, buckets: list[str]) -> list[str]:
    checks = [("data", lambda: check_data(cfg)), ("gpu", lambda: check_gpu(cfg)), ("disk", lambda: check_disk(cfg))]
    if publish:
        checks.append(("secrets", check_secrets))
        if all((os.environ.get(k) or "").strip() for k in SECRETS):
            checks += [("neon", lambda: check_postgres(os.environ["DATABASE_URL"])),
                       ("r2", lambda: check_r2(buckets))]
    problems = []
    for _, fn in checks:
        try:
            print(f"  ok   {fn()}", flush=True)
        except Problem as e:
            problems.append(str(e))
            print(f"  FIX  {e}", flush=True)
    if not publish:
        print("  --   publishing is off: the model stays in this notebook's Output (guide 11.4 publishes it by hand)")
    return problems


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/full.yaml")
    ap.add_argument("--publish", action="store_true", help="also check the secrets, Neon and R2")
    ap.add_argument("--buckets", nargs="*", default=["fashion-models", "fashion-images"])
    a = ap.parse_args(argv)
    print("Checking the settings before training:")
    problems = run_checks(load_config(a.config), a.publish, a.buckets)
    if problems:
        print(f"\nSTOPPED BEFORE TRAINING: {len(problems)} thing(s) to fix, listed above after FIX. "
              "Fix them, then Save Version > Save & Run All again.", flush=True)
        sys.exit(1)
    print("All checks passed.")


if __name__ == "__main__":
    main()
