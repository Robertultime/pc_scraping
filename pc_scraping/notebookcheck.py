"""Notebookcheck benchmark lists: scores measured on real laptops.

PassMark mixes desktop, server and laptop chips and has gaps for Apple,
Snapdragon and recent Intel integrated graphics. Notebookcheck lists mobile
chips only, with 3DMark and Cinebench results averaged over the laptops they
reviewed, so it is used as a second source for each component.
"""
from __future__ import annotations

import logging
import re

import pandas as pd
from bs4 import BeautifulSoup, Tag

from . import config
from .http import get_soup

log = logging.getLogger(__name__)
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def _value(cell: Tag) -> float | None:
    span = cell.find("span", class_=re.compile(r"^bl_med_val"))
    if span is None:
        return None
    # The value is the span's own text; <sup> holds a sample count or a percentage.
    own = "".join(t for t in span.find_all(string=True, recursive=False))
    m = _NUMBER.search(own.replace(",", ""))
    return float(m.group()) if m else None


def parse_benchmark_table(soup: BeautifulSoup) -> pd.DataFrame:
    """One row per chip, one column per benchmark (only the value columns)."""
    tables = soup.find_all("table")
    if not tables:
        return pd.DataFrame(columns=["Name", "URL"])
    table = max(tables, key=lambda t: len(t.find_all("tr")))
    rows = table.find_all("tr")
    header = [re.sub(r"\s+", " ", c.get_text(" ")).strip() for c in rows[0].find_all(["td", "th"])]
    start = next((i for i, h in enumerate(header) if h.startswith("Perf. Rating")), None)
    if start is None:
        log.warning("Notebookcheck table has no 'Perf. Rating' column")
        return pd.DataFrame(columns=["Name", "URL"])
    bench_names = header[start:]

    records = []
    for tr in rows[1:]:
        values = tr.find_all("td", class_="value")
        cells = tr.find_all("td")
        if not values or len(cells) < 2:
            continue  # class description rows
        link = cells[1].find("a")
        record = {"Name": re.sub(r"\s+", " ", cells[1].get_text(" ")).strip(), "URL": link.get("href") if link else None}
        record.update({name: _value(cell) for name, cell in zip(bench_names, values)})
        records.append(record)
    return pd.DataFrame(records).drop_duplicates("Name")


def _scrape(url: str) -> pd.DataFrame:
    soup = get_soup(url)
    if soup is None:
        raise RuntimeError(f"Could not load {url}")
    return parse_benchmark_table(soup)


def _as_bench(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Shape one column like the PassMark tables: Name, Note, URL."""
    if column not in df:
        raise RuntimeError(f"Notebookcheck column {column!r} not found")
    out = df[["Name", column, "URL"]].rename(columns={column: "Note"}).dropna(subset=["Note"])
    return out.sort_values("Note", ascending=False).reset_index(drop=True)


def scrape_gpu() -> dict[str, pd.DataFrame]:
    df = _scrape(config.NBC_GPU_URL)
    # Time Spy only runs on Windows; the overall rating also covers Apple GPUs.
    return {"nbc_gpu_timespy": _as_bench(df, "3DMark Time Spy Graphics"),
            "nbc_gpu_rating": _as_bench(df, "Perf. Rating")}


def scrape_cpu() -> dict[str, pd.DataFrame]:
    df = _scrape(config.NBC_CPU_URL)
    return {
        "nbc_cpu_multi": _as_bench(df, "Cinebench R23 Multi Core"),
        "nbc_cpu_single": _as_bench(df, "Cinebench R23 Single Core"),
    }
