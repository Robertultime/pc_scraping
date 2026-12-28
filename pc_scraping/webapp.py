"""Export the database as a small web app (static files, no server).

``build()`` writes two files:

* ``index.html``: the whole app with its data inside; opens with a double click.
* ``laptops.json``: the data alone, for hosting ``web/`` as separate files.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import config, db, history, pipeline, scoring

WEB_DIR = config.ROOT / "web"
OUT_DIR = config.ROOT / "site"
MIN_DROP = 0.05


def _clean(value):
    """JSON-friendly scalar: None for missing, int when the number is whole."""
    if value is None or pd.isna(value):
        return None
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, bool):
        return value
    value = round(float(value), 2)
    return int(value) if value.is_integer() else value


def _first(row, *cols):
    return next((v for v in (_clean(row[c]) for c in cols) if v is not None), None)


def export_data(path: Path | None = None) -> dict:
    """Current laptops with their sub-scores and price changes, ready for the page."""
    current = db.load_current(path)
    if current.empty:
        raise FileNotFoundError(f"No laptops in {path or config.DB_PATH}. Run `python -m pc_scraping scrape` first.")
    benches = {kind: db.load_benchmark(kind, path) for kind in pipeline.BENCH_KINDS}
    df = scoring.prepare(pipeline.merge_sources(current), benches)
    prices = db.load_prices(df["laptop_id"], path)
    scrapes = db.scrape_dates(path)

    # A row can also mean another shop at the same price: only new prices are of interest here.
    moves = prices[prices["Price"] != prices.groupby("laptop_id")["Price"].shift()]
    changes = {int(i): [[str(d.date()), _clean(p)] for d, p in zip(g["Date"], g["Price"])]
               for i, g in moves.groupby("laptop_id")}
    drops = {}
    for row in history.price_drops(df, prices, min_drop=MIN_DROP).to_dict("records"):
        day = str(row["Dropped_on"].date())
        # The fall happened somewhere between the previous scrape of that site and this one.
        previous = [d for d in scrapes.get(row["Source"], []) if d < day]
        drops[int(row["laptop_id"])] = {"high": _clean(row["Recent_high"]), "on": day,
                                        "prev": previous[-1] if previous else None}

    laptops = []
    for row in df.to_dict("records"):
        i = int(row["laptop_id"])
        item = {
            "id": i, "name": _clean(row["Name"]), "price": _clean(row["Price"]), "url": _clean(row["PC_url"]),
            "seller": _clean(row["Seller"]), "site": row["Source"], "sites": row["Offers"], "img": _clean(row["Img_url"]),
            "cpu": _first(row, "CPU"), "gpu": _first(row, "GPU"),
            "ram": _clean(row["RAM_Go"]), "disk": _clean(row["Mem_Go"]), "inch": _clean(row["Screen_in"]),
            "hz": _clean(row["Screen_Hz"]), "panel": _clean(row["Panel"]), "w": _clean(row["Res_w"]), "h": _clean(row["Res_h"]),
            "touch": True if row["Touch"] else None, "os": _clean(row["OS"]),
            "wh": _clean(row["Battery_Wh"]), "life": _clean(row["Battery_h"]),
            "conf": _clean(row["Confidence"]), "odd": True if row["Suspicious_price"] else None,
            "notes": [round(float(row[k]), 3) for k in scoring.DEFAULT_WEIGHTS],
            "history": changes[i] if len(changes[i]) > 1 else None, "since": changes[i][-1][0], "drop": drops.get(i),
        }
        laptops.append({k: v for k, v in item.items() if v is not None})
    return {"updated": max(d[-1] for d in scrapes.values()), "scrapes": scrapes,
            "weights": scoring.DEFAULT_WEIGHTS, "laptops": laptops}


def to_json(data: dict) -> str:
    """One laptop per line, so the file stays readable and diffs stay small."""
    dump = lambda x: json.dumps(x, ensure_ascii=False, separators=(",", ":"))
    head = dump({k: v for k, v in data.items() if k != "laptops"})[:-1]
    return head + ',"laptops":[\n' + ",\n".join(map(dump, data["laptops"])) + "\n]}\n"


def build(out: Path | None = None, path: Path | None = None) -> Path:
    out = Path(out or OUT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    text = to_json(export_data(path))
    (out / "laptops.json").write_text(text, encoding="utf-8")
    page = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    logic = (WEB_DIR / "logic.js").read_text(encoding="utf-8")
    for tag, content in (
        ('<script src="logic.js"></script>', f"<script>\n{logic}</script>"),
        # "<" can only appear inside JSON strings; escaped, no listing can close the tag.
        ('<script id="data" type="application/json"></script>',
         '<script id="data" type="application/json">' + text.replace("<", "\\u003c") + "</script>"),
    ):
        if page.count(tag) != 1:
            raise RuntimeError(f"web/index.html must contain {tag} exactly once")
        page = page.replace(tag, content)
    target = out / "index.html"
    target.write_text(page, encoding="utf-8")
    return target
