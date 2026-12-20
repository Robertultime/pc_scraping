"""Scrape the laptop category of ledenicheur.fr.

The page embeds its data as ``window.__REACT_QUERY_STATE__ = JSON.parse('...')``.
The argument is a JavaScript single-quoted string (backslashes, quotes and
non-ASCII characters escaped), holding JSON. Reading it is more reliable than
reading the generated CSS class names of the HTML.
"""
from __future__ import annotations

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from . import config
from .http import get_html
from .laptops import COLUMNS

log = logging.getLogger(__name__)
PAGE_SIZE = 44
_STATE = re.compile(r"window\.__REACT_QUERY_STATE__\s*=\s*JSON\.parse\('((?:[^'\\]|\\.)*)'\)", re.S)
_JS_ESCAPE = re.compile(r"\\(x[0-9A-Fa-f]{2}|u[0-9A-Fa-f]{4}|.)", re.S)
_SIMPLE = {"n": "\n", "r": "\r", "t": "\t", "b": "\b", "f": "\f", "v": "\v", "0": "\0"}

# Property ids used by the site for the listing's spec columns.
PROP_SCREEN, PROP_RAM, PROP_CPU, PROP_GPU = "4461", "11288", "1584", "1124"

_CPU_IN_NAME = re.compile(
    r"(Core\s+Ultra\s+X?\d\s+\d{3}[A-Z]*|Core\s+i\d-\w+|Core\s+\d\s+\w+|Ryzen\s+(?:AI\s+)?(?:Max\+?\s+|\d\s+)(?:HX\s+|PRO\s+)?\w+"
    r"|Snapdragon\s+X\d?(?:\s+(?:Elite|Plus))?(?:\s+Extreme)?|Apple\s+M\d(?:\s+(?:Pro|Max))?|M\d(?:\s+(?:Pro|Max))?(?=\s+\d+C)"
    r"|Celeron\s+\w+|Pentium\s+\w+|Intel\s+N\d{2,3}|Athlon\s+\w+(?:\s+\w+)?|Kompanio\s+\w+)",
    re.I,
)
_STORAGE_IN_NAME = re.compile(r"(\d+(?:[.,]\d+)?)\s*(Go|To)\s*(SSD|HDD|eMMC|UFS)", re.I)


def decode_js_string(literal: str) -> str:
    def repl(m: re.Match) -> str:
        esc = m.group(1)
        if esc[0] in "xu" and len(esc) > 1:
            return chr(int(esc[1:], 16))
        return _SIMPLE.get(esc, esc)

    return _JS_ESCAPE.sub(repl, literal)


def extract_state(html: str) -> dict | None:
    m = _STATE.search(html)
    return json.loads(decode_js_string(m.group(1))) if m else None


def find_products_slice(state) -> dict | None:
    stack = [state]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            if node.get("__typename") == "ProductsSlice":
                return node
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return None


def _prop(product: dict, prop_id: str):
    for node in (product.get("properties") or {}).get("nodes") or []:
        if node.get("id") == prop_id:
            return node.get("number") if node.get("type") == "decimal" else node.get("value")
    return None


def product_row(p: dict) -> dict | None:
    price = (p.get("priceSummary") or {}).get("regular")
    if not price or not p.get("pathName"):
        return None
    name = re.sub(r"\s+", " ", p.get("name") or "").strip()
    cpu = _prop(p, PROP_CPU)
    if not cpu:  # often empty: the model name usually says it
        m = _CPU_IN_NAME.search(name)
        cpu = m.group(1) if m else None
    gpu = _prop(p, PROP_GPU)
    if gpu in ("Non inclus",):
        gpu = None
    screen, ram = _prop(p, PROP_SCREEN), _prop(p, PROP_RAM)
    storage = _STORAGE_IN_NAME.search(name)
    store = ((p.get("cheapestPrice") or {}).get("store") or {}).get("name")
    return {
        "Name": name,
        "Screen": f'Écran {screen}"' if screen else None,
        "Res": None,
        "Price": float(price),
        "GPU": gpu,
        "CPU": cpu,
        "RAM": f"{int(ram)} Go" if ram else None,
        "Memory": f"{storage.group(1)} {storage.group(2)} ({storage.group(3).upper()})" if storage else None,
        "OS": None,
        "Wifi": None,
        "Seller": store,
        "PC_url": config.LDN_ROOT + p["pathName"],
        "Img_url": (p.get("media") or {}).get("first"),
    }


def parse_page(html: str) -> tuple[list[dict], int]:
    """Rows of one listing page, and the total number of products."""
    state = extract_state(html)
    products = find_products_slice(state) if state else None
    if not products:
        return [], 0
    rows = [r for r in (product_row(p) for p in products.get("products") or []) if r]
    return rows, int(products.get("productsCount") or 0)


def _fetch(offset: int) -> list[dict] | None:
    url = config.LDN_LAPTOPS_URL if offset == 0 else f"{config.LDN_LAPTOPS_URL}?offset={offset}"
    html = get_html(url)
    return parse_page(html)[0] if html is not None else None


def scrape_laptops(max_pages: int | None = None, workers: int = config.DEFAULT_WORKERS) -> pd.DataFrame:
    first = get_html(config.LDN_LAPTOPS_URL)
    if first is None:
        raise RuntimeError(f"Could not load {config.LDN_LAPTOPS_URL}")
    rows, total = parse_page(first)
    pages = max(1, -(-total // PAGE_SIZE))
    if max_pages:
        pages = min(pages, max_pages)
    log.info("Ledenicheur: %d products on %d pages", total, pages)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for page_rows in pool.map(_fetch, [i * PAGE_SIZE for i in range(1, pages)]):
            rows.extend(page_rows or [])
    df = pd.DataFrame(rows, columns=COLUMNS)
    return df.drop_duplicates("PC_url").reset_index(drop=True)

