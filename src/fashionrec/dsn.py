"""Clean up a pasted database address (DATABASE_URL) before connecting.

Copying from a web page often brings a leading space or line break, quotes, or Neon's `psql '...'`
wrapper. psycopg then fails with a confusing `invalid connection option "postgresql://..."`.
"""
from __future__ import annotations

import os

_INVISIBLE = "﻿​‌‍⁠ "


def clean_dsn(dsn: str | None) -> str | None:
    if dsn is None:
        return None
    s = dsn.strip().strip(_INVISIBLE).strip()
    if s.startswith("psql "):
        s = s[5:].strip()
    while len(s) >= 2 and s[0] == s[-1] and s[0] in "'\"":
        s = s[1:-1].strip().strip(_INVISIBLE).strip()
    return s or None


def database_url() -> str | None:
    """DATABASE_URL from the environment, cleaned; None when unset or blank."""
    return clean_dsn(os.environ.get("DATABASE_URL"))


def clean_endpoint(url: str | None) -> str | None:
    """R2_ENDPOINT reduced to https://<host>, cleaned like clean_dsn.

    Cloudflare's bucket page shows the S3 API address with the bucket name on the end
    (https://<account>.r2.cloudflarestorage.com/fashion-models); boto3 needs it without.
    """
    s = clean_dsn(url)
    if not s:
        return None
    if "://" not in s:
        s = "https://" + s
    scheme, _, rest = s.partition("://")
    return f"{scheme}://{rest.split('/', 1)[0]}"
