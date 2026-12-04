"""Smoke test of the whole system on a tiny synthetic dataset: train, evaluate, export, serve."""
from __future__ import annotations

import io
import json

import numpy as np
import pytest
from PIL import Image

from fashionrec.eval.metrics import apk, map_at_k


def test_report_has_all_models(artifacts):
    _, report = artifacts
    assert set(report["retrievers"]) >= {"popular", "als", "lightgcn", "two_tower", "repurchase+popular"}
    assert set(report["rankers"]) == {"lightgbm", "deepfm"}
    for m in list(report["retrievers"].values()) + list(report["rankers"].values()):
        assert 0.0 <= m["map@12"] <= 1.0
    assert report["test_candidates"]["candidate_recall"] > 0


def test_artifacts_written(artifacts):
    root, _ = artifacts
    a = root / "artifacts"
    for f in ["manifest.json", "metrics.json", "items.parquet", "img_emb.npy", "item_tt.npy", "user_tt.npy",
              "recs.parquet", "customers.parquet", "history.parquet", "user_tower.onnx", "popular.npy"]:
        assert (a / f).exists(), f
    m = json.loads((a / "manifest.json").read_text(encoding="utf-8"))
    assert np.load(a / "item_tt.npy").shape == (m["n_items"], m["tt_dim"])


@pytest.fixture(scope="session")
def client(artifacts, tmp_path_factory):
    import os

    from fastapi.testclient import TestClient
    root, _ = artifacts
    os.environ["ARTIFACTS_URI"] = str(root / "artifacts")
    os.environ["EVENTS_DB"] = str(tmp_path_factory.mktemp("ev") / "events.sqlite")
    os.environ.pop("DATABASE_URL", None)
    from fashionrec.serving.app import app
    with TestClient(app) as c:
        yield c


def test_api_flow(client):
    assert client.get("/health").json()["status"] == "ok"
    cust = client.get("/api/customers/sample?n=3").json()
    assert cust
    cid = cust[0]["customer_id"]
    assert "history" in client.get(f"/api/customers/{cid}").json()
    r = client.get(f"/api/recommend/{cid}").json()
    assert r["model"] in ("lightgbm", "deepfm") and len(r["items"]) == 12
    assert client.get("/api/recommend/not-a-customer").status_code == 404

    aid = r["items"][0]["article_id"]
    assert len(client.get(f"/api/items/{aid}/similar?k=5").json()) == 5
    assert len(client.get("/api/search?q=red dress&k=5").json()) == 5
    buf = io.BytesIO()
    Image.new("RGB", (64, 96), (200, 30, 40)).save(buf, "JPEG")
    res = client.post("/api/search/image?k=4", files={"file": ("x.jpg", buf.getvalue(), "image/jpeg")})
    assert res.status_code == 200 and len(res.json()) == 4
    ns = client.post("/api/recommend/new-shopper", json={"liked": [aid], "k": 6}).json()
    assert len(ns["items"]) == 6 and aid not in [i["article_id"] for i in ns["items"]]

    t = client.get(f"/api/targeting/{aid}?k=20").json()
    assert len(t["customers"]) == 20 and abs(sum(a["share"] for a in t["age_mix"]) - 1) < 0.01
    assert client.get(f"/api/targeting/{aid}/audience.csv?k=5").text.startswith("customer_id")

    client.post("/api/events", json={"customer_id": cid, "article_id": aid, "event": "click", "model": r["model"]})
    ab = client.get("/api/metrics/online").json()["ab_test"]
    assert ab and ab[0]["clicks"] >= 1
    assert "rankers" in client.get("/api/metrics").json()


def test_map_at_k():
    assert apk({1, 2}, [1, 3, 2]) == pytest.approx((1 + 2 / 3) / 2)
    assert map_at_k({0: {5}}, {0: [5]}) == 1.0
    assert map_at_k({0: {5}}, {}) == 0.0


def _ab_totals(client):
    return {r["model"]: (r["impressions"], r["clicks"]) for r in client.get("/api/metrics/online").json()["ab_test"]}


def test_only_ab_assigned_picks_are_counted(client):
    cid = client.get("/api/customers/sample?n=1").json()[0]["customer_id"]
    models = client.get("/api/config").json()["models"]
    before = _ab_totals(client)
    for m in models:                                   # previews of a named ranker are not logged
        r = client.get(f"/api/recommend/{cid}?model={m}").json()
        assert r["model"] == m and r["ab_assigned"] is False
    assert _ab_totals(client) == before
    r = client.get(f"/api/recommend/{cid}").json()     # the A/B assignment is logged
    assert r["ab_assigned"] is True
    after = _ab_totals(client)
    assert after[r["model"]][0] == before.get(r["model"], (0, 0))[0] + len(r["items"])
    assert client.get(f"/api/recommend/{cid}?model=nope").status_code == 400


def test_shopper_results_are_on_sale(client, artifacts):
    import pandas as pd
    root, _ = artifacts
    items = pd.read_parquet(root / "artifacts" / "items.parquet")
    on_sale = set(items.loc[items["on_sale"], "article_id"].astype(int))
    aid = int(items.loc[items["on_sale"], "article_id"].iloc[0])
    lists = [client.get("/api/search?q=blue top&k=60").json(),
             client.get(f"/api/items/{aid}/similar?k=60").json(),
             client.post("/api/recommend/new-shopper", json={"liked": [aid], "k": 60}).json()["items"]]
    for res in lists:
        assert res and {i["article_id"] for i in res} <= on_sale
        assert len({i["article_id"] for i in res}) == len(res)          # no duplicates or padding
    sim = {i["article_id"] // 1000 for i in lists[1]}
    assert aid // 1000 not in sim                                       # other colours of the same product left out


def test_targeting_leaves_out_past_buyers(client, artifacts):
    import pandas as pd
    root, _ = artifacts
    a = root / "artifacts"
    hist = pd.read_parquet(a / "history.parquet")
    cust = pd.read_parquet(a / "customers.parquet").set_index("cidx")["customer_id"]
    items = pd.read_parquet(a / "items.parquet").set_index("aidx")["article_id"]
    aidx = int(pd.Series([x for h in hist["items"] for x in h]).value_counts().index[0])   # most bought product
    buyers = {cust[c] for c, h in zip(hist["cidx"], hist["items"]) if aidx in list(h) and c in cust.index}
    assert buyers
    t = client.get(f"/api/targeting/{int(items[aidx])}?k=5000").json()
    got = {c["customer_id"] for c in t["customers"]}
    assert got and not (got & buyers)
    assert len(got) == len(t["customers"])
    assert client.get("/api/targeting/123?k=5").status_code == 404


def test_event_validation(client):
    aid = client.get("/api/items/browse?k=1").json()[0]["article_id"]
    assert client.post("/api/events", json={"article_id": aid, "event": "like", "surface": "new_shopper"}).status_code == 200
    assert client.post("/api/events", json={"article_id": aid, "event": "like", "surface": "anything"}).status_code == 422
    assert client.post("/api/events", json={"article_id": aid, "event": "buy"}).status_code == 422


def test_team_key(client, monkeypatch):
    aid = client.get("/api/items/browse?k=1").json()[0]["article_id"]
    team = ["/api/metrics", "/api/metrics/online", f"/api/targeting/{aid}?k=5", f"/api/targeting/{aid}/audience.csv?k=5"]
    assert client.get("/api/config").json()["team_locked"] is False
    assert all(client.get(p).status_code == 200 for p in team)          # no key set: open, as on the laptop
    monkeypatch.setenv("TEAM_KEY", "s3cret-key")
    assert client.get("/api/config").json()["team_locked"] is True
    for p in team:
        assert client.get(p).status_code == 401
        assert client.get(p, headers={"X-Team-Key": "wrong"}).status_code == 401
        assert client.get(p, headers={"X-Team-Key": "s3cret-key"}).status_code == 200
    assert client.get(f"/api/targeting/{aid}?k=5&key=s3cret-key").status_code == 200
    shopper = ["/api/customers/sample?n=1", "/api/search?q=red dress&k=3", f"/api/items/{aid}/similar?k=3", "/"]
    assert all(client.get(p).status_code == 200 for p in shopper)       # shopper pages never need the key


def test_photo_search_reads_any_photo_and_explains_failures(client, monkeypatch):
    import fashionrec.serving.app as appmod
    for fmt, mode in [("PNG", "RGBA"), ("WEBP", "RGB"), ("JPEG", "CMYK"), ("GIF", "P")]:
        buf = io.BytesIO()
        Image.new(mode, (300, 200)).save(buf, fmt)
        r = client.post("/api/search/image?k=3", files={"file": ("x", buf.getvalue())})
        assert r.status_code == 200 and len(r.json()) == 3, (fmt, r.text)
    assert client.post("/api/search/image", files={"file": ("x", b"not a photo")}).status_code == 400

    class Broken:
        name = "clip"

        def encode_images(self, images):
            raise RuntimeError("Failed to allocate memory")
    monkeypatch.setitem(appmod.S, "enc", Broken())
    buf = io.BytesIO()
    Image.new("RGB", (50, 50)).save(buf, "PNG")
    r = client.post("/api/search/image", files={"file": ("x", buf.getvalue())})
    assert r.status_code == 500
    assert r.json()["detail"]["reason"] == "RuntimeError: Failed to allocate memory"


def test_page_lets_people_type():
    """An on...= handler that returns false cancels the key press: nothing could be typed into any box (Dec 2026)."""
    import re
    from pathlib import Path
    page = (Path(__file__).resolve().parent.parent / "src/fashionrec/serving/static/index.html").read_text("utf-8")
    bad = re.findall(r"\.on(?:key\w+|input|beforeinput)\s*=\s*\(?\w*\)?\s*=>\s*[^{\s]", page)
    assert not bad, f"key handlers must use {{ }} so they never return false: {bad}"


def test_products_without_a_photo_stay_out_of_search(artifacts, tmp_path):
    """Their text vector stands in for the photo one and text-to-text matches score far higher, so before Dec 2026
    they filled the top of every text search on the full H&M data, each showing "no photo"."""
    import shutil

    import pandas as pd

    from fashionrec.serving.store import LocalStore
    src = artifacts[0] / "artifacts"
    dst = tmp_path / "a"
    shutil.copytree(src, dst)
    items = pd.read_parquet(dst / "items.parquet")
    no_photo = items.index[::2]
    items.loc[no_photo, "has_image"] = False
    items.to_parquet(dst / "items.parquet")
    img, txt = np.load(dst / "img_emb.npy"), np.load(dst / "txt_emb.npy")
    img[items.loc[no_photo, "aidx"].to_numpy()] = txt[items.loc[no_photo, "aidx"].to_numpy()]
    np.save(dst / "img_emb.npy", img)
    store = LocalStore(dst)
    q = store.txt[int(items.loc[no_photo[0], "aidx"])]                 # a query worded like a no-photo product
    for res in (store.search_vec(q, 20), store.similar(int(items.loc[no_photo[0], "aidx"]), 10)):
        assert res and all(r["has_image"] for r in res)
