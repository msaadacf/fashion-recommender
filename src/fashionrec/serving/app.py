"""FastAPI service: recommendations, shop by photo, text search, targeting, A/B logging, web UI.

    ARTIFACTS_URI=artifacts/sample THUMBS_DIR=data/work_sample/thumbs \
        uvicorn fashionrec.serving.app:app --port 8080

Shopper endpoints are public. Team endpoints (campaign targeting, the audience CSV with customer ids,
model metrics) need the X-Team-Key header (or ?key=) when the TEAM_KEY environment variable is set.
"""
from __future__ import annotations

import csv
import hmac
import io
import json
import logging
import os
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from ..dsn import database_url
from .artifacts import peak_memory_mb, resolve_artifacts
from .clip_runtime import load_runtime
from .store import EventLog, ab_variant, open_store

log = logging.getLogger("fashionrec")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
STATIC = Path(__file__).parent / "static"
S: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    t = time.time()
    art = resolve_artifacts()
    # CLIP first, while memory is emptiest: each large file is loaded and then freed before the next one
    S["enc"] = load_runtime(art, json.loads((art / "manifest.json").read_text(encoding="utf-8"))["encoder"])
    S["store"] = open_store(art)
    S["events"] = EventLog(database_url(), os.environ.get("EVENTS_DB", str(Path(tempfile.gettempdir()) / "fashionrec-events.sqlite")))
    S["image_base"] = os.environ.get("IMAGE_BASE_URL", "/images")
    log.info("ready in %.1fs: %s items, encoder=%s, store=%s, peak memory %s MB", time.time() - t,
             len(S["store"].items), S["enc"].name, type(S["store"]).__name__, f"{peak_memory_mb() or 0:.0f}")
    yield


app = FastAPI(title="Fashion Recommender", version="1.0", lifespan=lifespan)
thumbs = os.environ.get("THUMBS_DIR")
if thumbs and Path(thumbs).exists():
    app.mount("/images", StaticFiles(directory=thumbs), name="images")


@app.middleware("http")
async def timing(request: Request, call_next):
    t = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - t) * 1000
    response.headers["X-Response-Time-ms"] = f"{ms:.1f}"
    if request.url.path.startswith("/api"):
        log.info("%s %s %d %.1fms", request.method, request.url.path, response.status_code, ms)
    return response


def store():
    return S["store"]


def team_only(x_team_key: str | None = Header(None), key: str | None = Query(None)):
    """Guards the team (merchandising and marketing) endpoints when TEAM_KEY is set."""
    expected = os.environ.get("TEAM_KEY")
    if not expected:
        return
    given = x_team_key or key or ""
    if not hmac.compare_digest(given.encode(), expected.encode()):
        raise HTTPException(401, "team key required")


TEAM = [Depends(team_only)]


def _aidx(article_id: int) -> int:
    a = store().article(article_id)
    if a is None:
        raise HTTPException(404, f"unknown article {article_id}")
    return a


# ------------------------------------------------------------------ meta
@app.get("/health")
def health():
    return {"status": "ok", "items": len(store().items)}


@app.get("/api/config")
def config():
    m = store().manifest
    return {"image_base": S["image_base"], "models": store().models, "encoder": S["enc"].name,
            "model_encoder": m["encoder"],
            "n_items": m["n_items"], "n_customers": m["n_customers_served"], "data_max_date": m["data_max_date"],
            "trained": m["created_utc"], "team_locked": bool(os.environ.get("TEAM_KEY"))}


@app.get("/api/metrics", dependencies=TEAM)
def metrics():
    return store().metrics


@app.get("/api/metrics/online", dependencies=TEAM)
def online_metrics():
    return {"ab_test": S["events"].ctr_by_model()}


# ------------------------------------------------------------------ customers + recommendations
@app.get("/api/customers/sample")
def sample_customers(n: int = Query(12, le=50)):
    return store().sample_customers(n)


@app.get("/api/customers/{customer_id}")
def get_customer(customer_id: str):
    c = store().customer(customer_id)
    if c is None:
        raise HTTPException(404, "unknown customer")
    return c


@app.get("/api/recommend/{customer_id}")
def recommend(customer_id: str, model: str = "auto"):
    models = store().models
    chosen = ab_variant(customer_id, models) if model == "auto" else model
    if chosen not in models:
        raise HTTPException(400, f"model must be one of {models} or auto")
    items = store().recommend(customer_id, chosen)
    if items is None:
        raise HTTPException(404, "unknown customer")
    fallback = not items
    if fallback:                       # no stored picks for this customer: show bestsellers instead
        items = store().browse(12)
    ab = model == "auto" and not fallback
    if ab:                             # only A/B-assigned picks count in the A/B test, not forced previews
        S["events"].log(customer_id, [i["article_id"] for i in items], "impression", chosen, "for_you")
    return {"customer_id": customer_id, "model": chosen, "ab_assigned": ab, "fallback": fallback, "items": items}


class NewShopper(BaseModel):
    liked: list[int] = Field(default_factory=list, description="article_ids the shopper liked")
    age_bucket: int = 0
    k: int = 24


@app.post("/api/recommend/new-shopper")
def new_shopper(body: NewShopper):
    liked = [a for a in (store().article(x) for x in body.liked) if a is not None]
    return {"items": store().new_shopper(liked, min(body.k, 60), body.age_bucket)}


# ------------------------------------------------------------------ catalogue, search, photo
@app.get("/api/items/browse")
def browse(k: int = Query(60, le=200)):
    return store().browse(k)


@app.get("/api/items/new")
def new_arrivals(k: int = Query(48, le=200)):
    return store().new_arrivals(k)


@app.get("/api/items/{article_id}")
def item(article_id: int):
    return store().item_cards([_aidx(article_id)])[0]


@app.get("/api/items/{article_id}/similar")
def similar(article_id: int, k: int = Query(12, le=60)):
    return store().similar(_aidx(article_id), k)


@app.get("/api/search")
def search(q: str = Query(..., min_length=2, max_length=200), k: int = Query(24, le=60)):
    vec = S["enc"].encode_texts([q])[0]
    return store().search_vec(vec, k)


def read_photo(data: bytes) -> Image.Image:
    """Any photo Pillow reads (JPG, PNG, WebP, AVIF, GIF...), upright, at most 1024 px: CLIP only sees 224 px."""
    try:
        img = Image.open(io.BytesIO(data))
        img.draft("RGB", (1024, 1024))          # JPEG: decode at reduced size, much less memory for phone photos
        img = ImageOps.exif_transpose(img)
        img.thumbnail((1024, 1024))
        return img.convert("RGB")
    except Exception:
        raise HTTPException(400, "not an image")


@app.post("/api/search/image")
def search_image(file: UploadFile = File(...), k: int = Query(24, le=60)):
    # a plain def: FastAPI runs it in a worker thread, so a photo search never holds up other requests
    data = file.file.read(8_000_001)
    if len(data) > 8_000_000:
        raise HTTPException(413, "image too large (8 MB max)")
    img = read_photo(data)
    try:
        vec = S["enc"].encode_images([img])[0]
    except Exception as e:
        log.exception("photo search failed")
        raise HTTPException(500, {"message": "Photo search failed on the server. Please try again.",
                                  "reason": f"{type(e).__name__}: {str(e)[:300]}"})
    return store().search_vec(vec, k, text_weight=0.0)


# ------------------------------------------------------------------ marketing targeting
@app.get("/api/targeting/{article_id}", dependencies=TEAM)
def targeting(article_id: int, k: int = Query(200, le=5000)):
    return store().targeting(_aidx(article_id), k)


@app.get("/api/targeting/{article_id}/audience.csv", dependencies=TEAM)
def targeting_csv(article_id: int, k: int = Query(1000, le=20000)):
    t = store().targeting(_aidx(article_id), k)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=["customer_id", "age", "club_member_status", "n_purchases", "score"])
    w.writeheader()
    w.writerows(t["customers"])
    buf.seek(0)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": f"attachment; filename=audience_{article_id}.csv"})


# ------------------------------------------------------------------ feedback loop
class Event(BaseModel):
    customer_id: str | None = None
    article_id: int
    event: str = Field(pattern="^(click|like|add_to_cart)$")
    model: str | None = None
    surface: str = Field("for_you", pattern="^(for_you|new_shopper|search|photo|similar)$")


@app.post("/api/events")
def event(e: Event):
    S["events"].log(e.customer_id, [e.article_id], e.event, e.model, e.surface)
    return {"ok": True}


# ------------------------------------------------------------------ web app
@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    log.exception("error on %s", request.url.path)
    return JSONResponse({"detail": "internal error"}, status_code=500)
