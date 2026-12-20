"""Scrape the laptop listing of comparez-malin.fr."""
from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from bs4 import BeautifulSoup, Tag

from . import config
from .http import get_soup

log = logging.getLogger(__name__)

PRODUCT_DIV_CLASS = "col-xs-12 col-sm-12 col-md-12 col-lg-6 col-xl-4 col-xxl-4 m-b-10"
PRICE_BUTTON_CLASS = "btn btn-md btn-squared btn-success price go"
COLUMNS = ["Name", "Screen", "Res", "Price", "GPU", "CPU", "RAM", "Memory", "OS", "Wifi", "Seller", "PC_url", "Img_url"]

# The listing used to put specs at fixed positions, but the number of <li>
# changes between products. Each spec is recognised by its content instead,
# and position is only a fallback for whatever is left (the GPU).
_SPEC_PATTERNS = [
    ("Screen", re.compile(r"^Écran", re.I)),
    ("Res", re.compile(r"^Résolution", re.I)),
    ("Wifi", re.compile(r"^(Wi-?Fi|Bluetooth)", re.I)),
    ("CPU", re.compile(r"\bc(?:oe|œ)urs\b", re.I)),
    ("RAM", re.compile(r"^\d+\s*Go\b(?!\s*\()", re.I)),  # "16 Go DDR5 - 5600 MHz" or just "24 Go"
    ("Memory", re.compile(r"^\d+(?:[.,]\d+)?\s*(Go|To)\s*\(", re.I)),
    ("OS", re.compile(r"^(Windows|macOS|Mac OS|Chrome ?OS|Linux|Ubuntu|Free ?DOS|Sans (OS|système))", re.I)),
]


def clean_text(node: Tag) -> str:
    text = node.get_text(" ").replace("\xa0", " ")
    return re.sub(r"\s+", " ", text).strip()


def classify_specs(items: list[str]) -> dict[str, str | None]:
    specs: dict[str, str | None] = {key: None for key, _ in _SPEC_PATTERNS}
    specs["GPU"] = None
    leftovers = []
    for text in items:
        key = next((k for k, pattern in _SPEC_PATTERNS if pattern.search(text)), None)
        if key is None:
            leftovers.append(text)
        elif specs[key] is None:
            specs[key] = text
        # else: a second screen or similar, ignored
    # Unrecognised lines come in page order: CPU (if it had no core count) then GPU.
    if specs["CPU"] is None and len(leftovers) >= 2:
        specs["CPU"] = leftovers.pop(0)
    if leftovers:
        specs["GPU"] = leftovers[0]
    return specs


def _parse_price(div: Tag) -> float | None:
    hidden = div.find("input", class_="product_price")
    raw = hidden["value"] if hidden and hidden.get("value") else None
    if raw is None:
        button = div.find("a", class_=PRICE_BUTTON_CLASS)
        if button is None:
            return None
        raw = button.get_text().replace("€", "").replace("\xa0", "").replace(" ", "").replace(",", ".")
    try:
        return float(raw)
    except ValueError:
        return None


def parse_product(div: Tag) -> dict | None:
    """Turn one product card into a row. Ads and cards without a price give None."""
    title = div.find("a", class_="white")
    price = _parse_price(div)
    specs_ul = div.find("ul", class_="specs") or div.find("ul")
    if title is None or price is None or specs_ul is None:
        return None

    imgs = div.find_all("img")
    seller_input = div.find("input", class_="product_offer")
    seller = seller_input["value"] if seller_input else (imgs[1].get("alt") if len(imgs) > 1 else None)
    href = title.get("href", "")

    row = {
        "Name": clean_text(title),
        "Price": price,
        "Seller": seller,
        "PC_url": href if href.startswith("http") else config.SITE_ROOT + href,
        "Img_url": imgs[0].get("src") if imgs else None,
    }
    row.update(classify_specs([clean_text(li) for li in specs_ul.find_all("li")]))
    return row


def parse_listing(soup: BeautifulSoup) -> list[dict]:
    rows = []
    for div in soup.find_all("div", class_=PRODUCT_DIV_CLASS):
        row = parse_product(div)
        if row:
            rows.append(row)
    return rows


def get_last_page(soup: BeautifulSoup) -> int:
    """Highest page number linked from the pagination (1 if there is none)."""
    pages = [int(a["rel"][0]) for a in soup.select("a.nojs[rel]") if a["rel"] and a["rel"][0].isdigit()]
    return max(pages, default=1)


def page_url(page: int) -> str:
    return config.LAPTOPS_URL if page == 1 else f"{config.LAPTOPS_URL}{page}/"


def scrape_laptops(max_pages: int | None = None, workers: int = config.DEFAULT_WORKERS) -> pd.DataFrame:
    first = get_soup(page_url(1))
    if first is None:
        raise RuntimeError(f"Could not load {config.LAPTOPS_URL}")
    last = get_last_page(first)
    if max_pages:
        last = min(last, max_pages)
    log.info("Scraping %d listing pages", last)

    rows = parse_listing(first)
    failed = []

    def fetch(page: int) -> tuple[int, list[dict] | None]:
        soup = get_soup(page_url(page))
        return page, parse_listing(soup) if soup else None

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for done, (page, page_rows) in enumerate(pool.map(fetch, range(2, last + 1)), start=2):
            if page_rows is None:
                failed.append(page)
            else:
                rows.extend(page_rows)
            if done % 25 == 0:
                log.info("  %d/%d pages", done, last)

    if failed:
        log.warning("%d pages failed: %s", len(failed), failed)
    df = pd.DataFrame(rows, columns=COLUMNS)
    # The same offer can show up on two pages if the listing shifts while we scrape.
    return df.drop_duplicates(subset=["PC_url", "Price"]).reset_index(drop=True)
