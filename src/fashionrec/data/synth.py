"""Generate a small synthetic dataset in the exact H&M Kaggle schema.

It exists so the whole pipeline (training, evaluation, API, UI) can run in
minutes on a laptop or in CI without the 30 GB competition download. Customers
have hidden tastes (colour, product type, department, price) and buy items that
match them, new items are released every week (including the test week, so the
cold-start path is exercised), and every article gets a drawn product photo
whose colour, shape and pattern follow its metadata, so image features carry
real signal.

    python -m fashionrec.data.synth --out data/sample --customers 4000
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

PRODUCT_TYPES = [
    # (product_type_no, name, product_group, garment_group_no, garment_group_name, shape, base_price)
    (272, "Trousers", "Garment Lower body", 1009, "Trousers", "trousers", 0.033),
    (265, "Dress", "Garment Full body", 1013, "Dresses Ladies", "dress", 0.040),
    (252, "Sweater", "Garment Upper body", 1003, "Knitwear", "sweater", 0.034),
    (255, "T-shirt", "Garment Upper body", 1002, "Jersey Basic", "tshirt", 0.012),
    (264, "Jacket", "Garment Upper body", 1007, "Outdoor", "jacket", 0.060),
    (274, "Skirt", "Garment Lower body", 1012, "Skirts", "skirt", 0.025),
    (273, "Shorts", "Garment Lower body", 1025, "Shorts", "shorts", 0.020),
    (258, "Blouse", "Garment Upper body", 1010, "Blouses", "shirt", 0.027),
    (245, "Hoodie", "Garment Upper body", 1005, "Jersey Fancy", "sweater", 0.030),
    (262, "Coat", "Garment Upper body", 1007, "Outdoor", "coat", 0.075),
    (259, "Shirt", "Garment Upper body", 1011, "Shirts", "shirt", 0.028),
    (253, "Top", "Garment Upper body", 1002, "Jersey Basic", "tshirt", 0.014),
]
COLOURS = [
    # (colour_group_code, name, rgb, perceived_master_id, perceived_master_name, value_id, value_name)
    (9, "Black", (20, 20, 22), 5, "Black", 4, "Dark"),
    (10, "White", (240, 240, 236), 9, "White", 3, "Light"),
    (13, "Beige", (215, 195, 160), 11, "Beige", 3, "Light"),
    (73, "Dark Blue", (25, 40, 95), 2, "Blue", 4, "Dark"),
    (71, "Light Blue", (150, 190, 230), 2, "Blue", 3, "Light"),
    (42, "Red", (190, 30, 40), 18, "Red", 2, "Medium Dusty"),
    (52, "Pink", (235, 150, 180), 4, "Pink", 3, "Light"),
    (93, "Dark Green", (30, 80, 50), 19, "Green", 4, "Dark"),
    (19, "Light Grey", (190, 190, 190), 12, "Grey", 3, "Light"),
    (72, "Blue", (40, 90, 190), 2, "Blue", 2, "Medium Dusty"),
    (32, "Yellow", (240, 210, 60), 8, "Yellow", 1, "Bright"),
    (12, "Light Beige", (230, 220, 200), 11, "Beige", 3, "Light"),
]
APPEARANCES = [
    (1010016, "Solid"), (1010017, "Stripe"), (1010001, "All over pattern"), (1010014, "Denim"),
]
INDEX_GROUPS = [
    # (index_group_no, name, index_code, index_name, section_no, section_name, department_no, department_name)
    (1, "Ladieswear", "A", "Ladieswear", 16, "Womens Everyday Collection", 1676, "Jersey"),
    (3, "Menswear", "F", "Menswear", 21, "Contemporary Casual", 7616, "Men Casual"),
    (2, "Divided", "D", "Divided", 52, "Divided Collection", 5883, "Divided Basics"),
    (26, "Sport", "S", "Sport", 5, "Ladies H&M Sport", 4242, "Ladies Sport Bottoms"),
    (4, "Baby/Children", "H", "Children Sizes 92-140", 46, "Kids Girl", 6515, "Kids Girl Tops"),
]
ADJECTIVES = ["Relaxed", "Slim", "Classic", "Oversized", "Cropped", "Soft", "Wide", "Fitted",
              "Ribbed", "Linen", "Denim", "Cotton", "Pleated", "Hooded", "Basic", "Tailored"]
FABRICS = ["cotton jersey", "soft fine-knit", "woven fabric", "washed denim", "airy linen blend",
           "ribbed jersey", "sweatshirt fabric", "recycled polyester", "viscose weave"]
FITS = ["a relaxed fit", "a slim fit", "an oversized fit", "a regular fit", "a cropped silhouette"]
DETAILS = ["a round neckline", "long sleeves", "short sleeves", "an elasticated waist",
           "side pockets", "a zip down the front", "buttons at the cuffs", "a drawstring hood",
           "dropped shoulders", "a high waist"]


def _draw_garment(shape: str, rgb, appearance: str, rng: np.random.Generator, size: int = 128) -> Image.Image:
    bg = tuple(int(v) for v in (245 - rng.integers(0, 12, 3)))
    img = Image.new("RGB", (size, int(size * 1.5)), bg)
    d = ImageDraw.Draw(img)
    w, h = img.size
    c = tuple(int(np.clip(v + rng.integers(-12, 12), 0, 255)) for v in rgb)
    cx = w // 2
    if shape in ("tshirt", "sweater", "shirt", "jacket", "coat"):
        body_h = {"coat": 0.75, "jacket": 0.5}.get(shape, 0.45) * h
        sleeve = 0.42 * h if shape in ("sweater", "shirt", "jacket", "coat") else 0.16 * h
        top = 0.15 * h
        d.polygon([(cx - 0.28 * w, top), (cx + 0.28 * w, top), (cx + 0.28 * w, top + body_h),
                   (cx - 0.28 * w, top + body_h)], fill=c)
        d.polygon([(cx - 0.28 * w, top), (cx - 0.45 * w, top + sleeve), (cx - 0.36 * w, top + sleeve),
                   (cx - 0.24 * w, top + 0.12 * h)], fill=c)
        d.polygon([(cx + 0.28 * w, top), (cx + 0.45 * w, top + sleeve), (cx + 0.36 * w, top + sleeve),
                   (cx + 0.24 * w, top + 0.12 * h)], fill=c)
        d.ellipse([cx - 0.08 * w, top - 0.03 * h, cx + 0.08 * w, top + 0.04 * h], fill=bg)
        if shape in ("shirt", "jacket", "coat"):
            d.line([(cx, top + 0.03 * h), (cx, top + body_h)], fill=tuple(max(0, v - 50) for v in c), width=2)
    elif shape == "dress":
        d.polygon([(cx - 0.15 * w, 0.12 * h), (cx + 0.15 * w, 0.12 * h), (cx + 0.38 * w, 0.88 * h),
                   (cx - 0.38 * w, 0.88 * h)], fill=c)
    elif shape == "skirt":
        d.polygon([(cx - 0.2 * w, 0.3 * h), (cx + 0.2 * w, 0.3 * h), (cx + 0.36 * w, 0.75 * h),
                   (cx - 0.36 * w, 0.75 * h)], fill=c)
    else:  # trousers / shorts
        leg = 0.85 * h if shape == "trousers" else 0.5 * h
        d.polygon([(cx - 0.25 * w, 0.12 * h), (cx + 0.25 * w, 0.12 * h), (cx + 0.27 * w, leg),
                   (cx + 0.04 * w, leg), (cx, 0.3 * h), (cx - 0.04 * w, leg), (cx - 0.27 * w, leg)], fill=c)
    # pattern overlay limited to garment pixels
    if appearance in ("Stripe", "All over pattern", "Denim"):
        arr = np.asarray(img).astype(np.int16)
        mask = np.abs(arr - np.array(bg)).sum(-1) > 30
        yy, xx = np.mgrid[0:h, 0:w]
        if appearance == "Stripe":
            pat = (yy // 6) % 2 == 0
            shade = 70
        elif appearance == "All over pattern":
            pat = ((xx // 9 + yy // 9) % 3 == 0) & ((xx % 9) < 4)
            shade = 90
        else:
            pat = ((xx + yy) % 5 == 0)
            shade = 40
        sel = mask & pat
        arr[sel] = np.clip(arr[sel] + (shade if sum(c) < 300 else -shade), 0, 255)
        img = Image.fromarray(arr.astype(np.uint8))
    return img


def generate(out: Path, n_customers: int = 4000, n_products: int = 450, weeks: int = 16,
             seed: int = 7, image_size: int = 128) -> None:
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    end = pd.Timestamp("2020-09-22")
    start = end - pd.Timedelta(days=7 * weeks - 1)

    # ---------------- articles ----------------
    rows = []
    for p in range(n_products):
        product_code = 100000 + p * 37 + int(rng.integers(0, 30))
        pt = PRODUCT_TYPES[rng.integers(len(PRODUCT_TYPES))]
        ig = INDEX_GROUPS[rng.choice(len(INDEX_GROUPS), p=[0.38, 0.22, 0.2, 0.1, 0.1])]
        app = APPEARANCES[rng.choice(len(APPEARANCES), p=[0.55, 0.2, 0.15, 0.1])]
        adj = ADJECTIVES[rng.integers(len(ADJECTIVES))]
        name = f"{adj} {pt[1].lower()}"
        # release week: most products exist before the window, ~25% are released inside it
        r = rng.random()
        if r < 0.70:
            release_days_back = int(rng.integers(7 * weeks, 7 * weeks + 300))
        elif r < 0.92:
            release_days_back = int(rng.integers(7, 7 * weeks))
        else:  # launched during the final (test) week: the cold-start case
            release_days_back = int(rng.integers(0, 7))
        n_var = int(rng.integers(1, 5))
        for v, ci in enumerate(rng.choice(len(COLOURS), n_var, replace=False)):
            col = COLOURS[ci]
            article_id = product_code * 1000 + 10 + v
            desc = (f"{name.capitalize()} in {rng.choice(FABRICS)} with {rng.choice(DETAILS)} "
                    f"and {rng.choice(FITS)}. {col[1]} colour, {app[1].lower()} look.")
            rows.append(dict(
                article_id=article_id, product_code=product_code, prod_name=name,
                product_type_no=pt[0], product_type_name=pt[1], product_group_name=pt[2],
                graphical_appearance_no=app[0], graphical_appearance_name=app[1],
                colour_group_code=col[0], colour_group_name=col[1],
                perceived_colour_value_id=col[5], perceived_colour_value_name=col[6],
                perceived_colour_master_id=col[3], perceived_colour_master_name=col[4],
                department_no=ig[6], department_name=ig[7], index_code=ig[2], index_name=ig[3],
                index_group_no=ig[0], index_group_name=ig[1], section_no=ig[4], section_name=ig[5],
                garment_group_no=pt[3], garment_group_name=pt[4], detail_desc=desc,
                _shape=pt[5], _rgb=col[2], _price=pt[6] * rng.uniform(0.6, 1.6),
                _release=release_days_back, _quality=rng.normal(0, 0.6),
                _type_i=PRODUCT_TYPES.index(pt), _col_i=int(ci), _ig_i=INDEX_GROUPS.index(ig),
            ))
    art = pd.DataFrame(rows)

    # ---------------- customers ----------------
    ages = np.clip(rng.gamma(4.0, 8.0, n_customers) + 16, 16, 90).astype(int)
    cust_ids = [hashlib.sha256(f"cust{seed}-{i}".encode()).hexdigest() for i in range(n_customers)]
    club = rng.choice(["ACTIVE", "PRE-CREATE", "LEFT CLUB"], n_customers, p=[0.92, 0.07, 0.01])
    news = rng.choice(["NONE", "Regularly", "Monthly"], n_customers, p=[0.64, 0.35, 0.01])
    fn = np.where(news == "Regularly", 1.0, np.nan)
    cust = pd.DataFrame(dict(
        customer_id=cust_ids, FN=fn, Active=fn, club_member_status=club,
        fashion_news_frequency=news, age=ages.astype(float),
        postal_code=[hashlib.sha256(f"pc{i % 900}".encode()).hexdigest() for i in range(n_customers)],
    ))
    cust.loc[rng.random(n_customers) < 0.01, "age"] = np.nan

    # hidden tastes
    n_t, n_c, n_g = len(PRODUCT_TYPES), len(COLOURS), len(INDEX_GROUPS)
    taste_t = rng.normal(0, 1.0, (n_customers, n_t))
    taste_c = rng.normal(0, 1.0, (n_customers, n_c)) * 1.4
    young = (ages < 28).astype(float)
    taste_g = rng.normal(0, 0.7, (n_customers, n_g))
    taste_g[:, 2] += 1.6 * young            # Divided skews young
    taste_g[:, 1] += rng.choice([2.2, -1.5], n_customers, p=[0.25, 0.75])  # menswear shoppers
    price_sens = rng.normal(0, 1, n_customers)
    activity = rng.lognormal(-0.3, 0.9, n_customers)

    t_i = art["_type_i"].to_numpy()
    c_i = art["_col_i"].to_numpy()
    g_i = art["_ig_i"].to_numpy()
    price = art["_price"].to_numpy()
    quality = art["_quality"].to_numpy()

    def utility(rows: np.ndarray) -> np.ndarray:
        return (taste_t[rows][:, t_i] + taste_c[rows][:, c_i] + taste_g[rows][:, g_i]
                - 25 * np.outer(price_sens[rows], price) + quality[None, :])

    # ---------------- transactions ----------------
    tx = []
    days = (end - start).days + 1
    release = art["_release"].to_numpy()
    article_ids = art["article_id"].to_numpy()
    for day in range(days):
        days_back = days - 1 - day
        date = start + pd.Timedelta(days=day)
        available = release >= days_back                     # released on/before this day
        age_days = np.maximum(release - days_back, 0)
        trend = np.where(available, 1.5 * np.exp(-age_days / 30.0), -np.inf)  # fresh items sell more
        p_shop = np.clip(activity * 0.035 * (1.25 if date.day_of_week >= 5 else 1.0), 0, 0.9)
        shoppers = np.flatnonzero(rng.random(n_customers) < p_shop)
        if len(shoppers) == 0:
            continue
        logits = utility(shoppers) + trend[None, :] + rng.gumbel(0, 1.0, (len(shoppers), len(art)))
        n_items = rng.integers(1, 4, len(shoppers))
        top = np.argsort(-logits, axis=1)[:, :3]
        channel = rng.choice([1, 2], len(shoppers), p=[0.3, 0.7])
        for s, cidx in enumerate(shoppers):
            for j in range(n_items[s]):
                a = top[s, j]
                tx.append((date, cust_ids[cidx], int(article_ids[a]),
                           round(float(price[a] * rng.uniform(0.85, 1.0)), 6), int(channel[s])))
    trans = pd.DataFrame(tx, columns=["t_dat", "customer_id", "article_id", "price", "sales_channel_id"])
    trans["t_dat"] = trans["t_dat"].dt.strftime("%Y-%m-%d")

    # ---------------- images ----------------
    img_root = out / "images"
    missing = set(rng.choice(article_ids, max(1, len(article_ids) // 100), replace=False).tolist())
    for r in art.to_dict("records"):
        if r["article_id"] in missing:
            continue  # H&M also has articles without photos
        sid = f"0{r['article_id']}"
        folder = img_root / sid[:3]
        folder.mkdir(parents=True, exist_ok=True)
        _draw_garment(r["_shape"], r["_rgb"], r["graphical_appearance_name"], rng, image_size).save(
            folder / f"{sid}.jpg", quality=88)

    art.drop(columns=[c for c in art.columns if c.startswith("_")]).to_csv(out / "articles.csv", index=False)
    cust.to_csv(out / "customers.csv", index=False)
    trans.to_csv(out / "transactions_train.csv", index=False)
    print(f"wrote {len(art):,} articles, {len(cust):,} customers, {len(trans):,} transactions to {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/sample")
    ap.add_argument("--customers", type=int, default=4000)
    ap.add_argument("--products", type=int, default=450)
    ap.add_argument("--weeks", type=int, default=16)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    generate(Path(a.out), a.customers, a.products, a.weeks, a.seed)


if __name__ == "__main__":
    main()
