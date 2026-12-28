"""Download PassMark CPU and GPU scores."""
from __future__ import annotations

import logging
from urllib.parse import urljoin

import pandas as pd
from bs4 import BeautifulSoup

from . import config
from .http import get_soup

log = logging.getLogger(__name__)
COLUMNS = ["Name", "Note", "Price ($)", "URL"]


def _number(text: str) -> float | None:
    cleaned = text.replace(",", "").replace("$", "").replace("*", "").strip()
    try:
        return float(cleaned)
    except ValueError:  # "NA"
        return None


def parse_chartlist(soup: BeautifulSoup, base_url: str) -> pd.DataFrame:
    # PassMark pages hold two lists: the scores (<li id="rk...">) and a
    # "value" list (<li id="pk...">) whose count is score per dollar. Only
    # the first one is wanted.
    items = soup.select("ul.chartlist li[id^=rk]")
    if not items:
        first = soup.find("ul", class_="chartlist")
        items = first.find_all("li") if first else []
    rows = []
    for li in items:
        name, count, price, link = (
            li.find("span", class_="prdname"),
            li.find("span", class_="count"),
            li.find("span", class_="price-neww"),
            li.find("a"),
        )
        score = _number(count.get_text()) if count else None
        if name is None or score is None:
            continue
        rows.append({
            "Name": name.get_text().strip(),
            "Note": int(score),
            "Price ($)": _number(price.get_text()) if price else None,
            "URL": urljoin(base_url, link["href"]) if link else None,
        })
    return pd.DataFrame(rows, columns=COLUMNS).drop_duplicates("Name")


def scrape_bench(urls: list[str]) -> pd.DataFrame:
    frames = []
    for url in urls:
        soup = get_soup(url)
        if soup is None:
            log.warning("Skipping %s", url)
            continue
        frames.append(parse_chartlist(soup, url))
    if not frames:
        raise RuntimeError(f"No benchmark page could be loaded from {urls}")
    df = pd.concat(frames, ignore_index=True)
    return df.drop_duplicates("Name").sort_values("Note", ascending=False).reset_index(drop=True)


def scrape_cpu_bench() -> pd.DataFrame:
    return scrape_bench(config.CPU_BENCH_URLS)


def scrape_gpu_bench() -> pd.DataFrame:
    return scrape_bench(config.GPU_BENCH_URLS)


def scrape_cpu_single_bench() -> pd.DataFrame:
    return scrape_bench(config.CPU_SINGLE_URLS)


def scrape_cpu_eff_bench() -> pd.DataFrame:
    return scrape_bench(config.CPU_EFF_URLS)
