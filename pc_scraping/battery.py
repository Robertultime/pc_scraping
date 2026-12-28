"""Battery capacity, read on each laptop's own page, and an estimate of the battery life.

The listing pages say nothing about the battery. comparez-malin's product pages give the
capacity in Wh almost always, and the life in hours rarely, so the life is estimated.
"""
from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from . import config, db
from .http import get_soup

log = logging.getLogger(__name__)

SOURCE = "comparez-malin"
RECHECK_DAYS = 60  # a page without a battery is read again after this long
BATCH = 100        # saved every BATCH pages, so an interrupted run keeps its work

_CAPACITY = re.compile(r"Capacité Wh\W*(\d+(?:[.,]\d+)?)\s*Wh")
_DEDICATED = re.compile(r"\b(rtx|gtx)\b|radeon rx|\barc a\d", re.I)

# Average watts when browsing the web, rounded from Notebookcheck's Wi-Fi tests (Wh / hours) of a few
# laptops per family. "guess" marks families without such a test. (CPU, needs a dedicated GPU, watts);
# first match wins. The AWS alerts use the same table (aws/scraper/lambda_function.py).
BROWSING_WATTS = [
    (r"\dhx", False, 18.0),
    (r"core ultra x?\d 3\d\d", True, 7.5),
    (r"", True, 10.0),
    (r"spark|ryzen ai max", False, 8.0),            # guess
    (r"apple m\d (pro|max)", False, 5.5),           # guess
    (r"apple", False, 4.0),
    (r"snapdragon x2 elite extreme", False, 5.5),
    (r"snapdragon", False, 4.5),
    (r"core ultra \d 2\d\dv", False, 3.5),
    (r"core ultra x?\d 3\d\dh", False, 4.5),
    (r"core ultra \d 3\d\d", False, 3.0),
    (r"ryzen ai", False, 5.5),
    (r"", False, 6.0),                              # guess, for older or basic CPUs
]


def parse_capacity(soup) -> float | None:
    found = _CAPACITY.search(soup.get_text(" "))
    return float(found[1].replace(",", ".")) if found else None


def browsing_watts(cpu, gpu) -> float:
    dedicated = bool(_DEDICATED.search(str(gpu)))
    return next(w for pattern, needs_gpu, w in BROWSING_WATTS
                if re.search(pattern, str(cpu), re.I) and (dedicated or not needs_gpu))


def estimated_hours(df: pd.DataFrame) -> pd.Series:
    """Hours of web browsing; missing when the capacity or the CPU is unknown."""
    watts = pd.Series([browsing_watts(c, g) for c, g in zip(df["CPU"], df["GPU"])], index=df.index, dtype=float)
    return (df["Battery_Wh"].astype(float) / watts).where(df["CPU"].notna())


def update(workers: int = config.DEFAULT_WORKERS, limit: int | None = None, path=None) -> int:
    """Read the pages of the listed laptops whose battery is not known yet. Returns how many were found."""
    todo = db.laptops_without_battery(SOURCE, RECHECK_DAYS, path)[:limit]
    log.info("Reading the battery on %d product pages", len(todo))
    found = failed = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for start in range(0, len(todo), BATCH):
            batch = todo[start:start + BATCH]
            soups = pool.map(lambda item: get_soup(item[1]), batch)
            read = {i: parse_capacity(soup) for (i, _), soup in zip(batch, soups) if soup is not None}
            db.save_batteries(read, path)
            found += sum(wh is not None for wh in read.values())
            failed += len(batch) - len(read)
            log.info("  %d/%d pages, %d batteries", start + len(batch), len(todo), found)
            if not read:
                raise RuntimeError("no product page could be loaded")
    if failed:
        log.warning("%d product pages failed; they are tried again next time", failed)
    return found
