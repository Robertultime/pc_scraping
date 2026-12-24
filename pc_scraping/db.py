"""SQLite storage.

One file (``data/pc_scraping.sqlite``) replaces the per-day CSV snapshots:

* ``laptops``: one row per offer page (URL), with its latest specs and the
  first and last day it was seen.
* ``prices``: a row only when the price (or the cheapest shop) changes, so a
  laptop whose price is stable for a month costs one row, not thirty.
* ``scrapes``: which source was scraped on which day, so "currently listed"
  means "seen in the latest scrape of its source".
* ``benchmarks``: latest score per chip and benchmark kind.
"""
from __future__ import annotations

import datetime as dt
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS laptops (
    id INTEGER PRIMARY KEY,
    source TEXT NOT NULL,
    url TEXT NOT NULL UNIQUE,
    name TEXT, screen TEXT, res TEXT, cpu TEXT, gpu TEXT, ram TEXT, memory TEXT,
    os TEXT, wifi TEXT, img_url TEXT,
    first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS laptops_source_seen ON laptops(source, last_seen);
CREATE TABLE IF NOT EXISTS prices (
    laptop_id INTEGER NOT NULL REFERENCES laptops(id),
    date TEXT NOT NULL,
    price REAL NOT NULL,
    seller TEXT,
    PRIMARY KEY (laptop_id, date)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS scrapes (
    source TEXT NOT NULL,
    date TEXT NOT NULL,
    items INTEGER NOT NULL,
    PRIMARY KEY (source, date)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS benchmarks (
    kind TEXT NOT NULL,
    name TEXT NOT NULL,
    score REAL NOT NULL,
    price_usd REAL,
    url TEXT,
    updated TEXT NOT NULL,
    PRIMARY KEY (kind, name)
) WITHOUT ROWID;
"""

# DataFrame column -> laptops table column
SPEC_COLUMNS = {
    "Name": "name", "Screen": "screen", "Res": "res", "CPU": "cpu", "GPU": "gpu", "RAM": "ram",
    "Memory": "memory", "OS": "os", "Wifi": "wifi", "Img_url": "img_url",
}


def connect(path: Path | None = None) -> sqlite3.Connection:
    path = Path(path or config.DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    return conn


def _none(value):
    return None if value is None or (isinstance(value, float) and pd.isna(value)) else value


def save_laptops(df: pd.DataFrame, source: str, date: dt.date | str | None = None, path: Path | None = None) -> int:
    """Store one scrape. Returns the number of price rows written."""
    day = str(date or dt.date.today())
    df = df.dropna(subset=["PC_url", "Price"])
    df = df[df["Price"] > 0].drop_duplicates("PC_url")
    written = 0
    with closing(connect(path)) as conn, conn:
        last = dict(
            ((row[0]), (row[1], row[2]))
            for row in conn.execute(
                """SELECT l.url, p.price, p.seller FROM laptops l
                   JOIN prices p ON p.laptop_id = l.id
                   WHERE p.date = (SELECT MAX(date) FROM prices WHERE laptop_id = l.id AND date <= ?)""",
                (day,),
            )
        )
        cols = list(SPEC_COLUMNS.values())
        for rec in df.to_dict("records"):
            specs = [_none(rec.get(k)) for k in SPEC_COLUMNS]
            conn.execute(
                f"""INSERT INTO laptops (source, url, {', '.join(cols)}, first_seen, last_seen)
                    VALUES (?, ?, {', '.join('?' * len(cols))}, ?, ?)
                    ON CONFLICT(url) DO UPDATE SET
                    {', '.join(f'{c} = COALESCE(excluded.{c}, {c})' for c in cols)},
                    first_seen = MIN(first_seen, excluded.first_seen),
                    last_seen = MAX(last_seen, excluded.last_seen)""",
                [source, rec["PC_url"], *specs, day, day],
            )
            price, seller = float(rec["Price"]), _none(rec.get("Seller"))
            if last.get(rec["PC_url"]) == (price, seller):
                continue
            (laptop_id,) = conn.execute("SELECT id FROM laptops WHERE url = ?", (rec["PC_url"],)).fetchone()
            conn.execute("INSERT OR REPLACE INTO prices VALUES (?, ?, ?, ?)", (laptop_id, day, price, seller))
            written += 1
        conn.execute("INSERT OR REPLACE INTO scrapes VALUES (?, ?, ?)", (source, day, len(df)))
    return written


def save_benchmark(kind: str, df: pd.DataFrame, date: dt.date | str | None = None, path: Path | None = None) -> None:
    day = str(date or dt.date.today())
    rows = [
        (kind, r["Name"], float(r["Note"]), _none(r.get("Price ($)")), _none(r.get("URL")), day)
        for r in df.dropna(subset=["Name", "Note"]).drop_duplicates("Name").to_dict("records")
    ]
    with closing(connect(path)) as conn, conn:
        conn.execute("DELETE FROM benchmarks WHERE kind = ?", (kind,))
        conn.executemany("INSERT INTO benchmarks VALUES (?, ?, ?, ?, ?, ?)", rows)


def load_benchmark(kind: str, path: Path | None = None) -> pd.DataFrame | None:
    with closing(connect(path)) as conn:
        df = pd.read_sql_query(
            'SELECT name AS "Name", score AS "Note", price_usd AS "Price ($)", url AS "URL", updated '
            "FROM benchmarks WHERE kind = ? ORDER BY score DESC",
            conn, params=(kind,),
        )
    return df if not df.empty else None


def load_current(path: Path | None = None) -> pd.DataFrame:
    """Laptops seen in the latest scrape of their source, with their current price."""
    with closing(connect(path)) as conn:
        df = pd.read_sql_query(
            f"""SELECT l.id AS laptop_id, l.source AS "Source", l.url AS "PC_url",
                       {', '.join(f'l.{c} AS "{k}"' for k, c in SPEC_COLUMNS.items())},
                       p.price AS "Price", p.seller AS "Seller", p.date AS "Price_since", l.first_seen AS "First_seen"
                FROM laptops l
                JOIN (SELECT source, MAX(date) AS date FROM scrapes GROUP BY source) s
                  ON s.source = l.source AND s.date = l.last_seen
                JOIN prices p ON p.laptop_id = l.id
                 AND p.date = (SELECT MAX(date) FROM prices WHERE laptop_id = l.id)""",
            conn,
        )
    return df


def load_prices(laptop_ids=None, path: Path | None = None) -> pd.DataFrame:
    """Price changes (one row per change), with name and last_seen."""
    query = """SELECT p.laptop_id, l.name AS "Name", l.source AS "Source", p.date AS "Date",
                      p.price AS "Price", p.seller AS "Seller", l.last_seen AS "Last_seen"
               FROM prices p JOIN laptops l ON l.id = p.laptop_id"""
    params: list = []
    if laptop_ids is not None:
        ids = [int(i) for i in laptop_ids]
        if not ids:
            return pd.DataFrame(columns=["laptop_id", "Name", "Source", "Date", "Price", "Seller", "Last_seen"])
        query += f" WHERE p.laptop_id IN ({', '.join('?' * len(ids))})"
        params = ids
    with closing(connect(path)) as conn:
        df = pd.read_sql_query(query + " ORDER BY p.laptop_id, p.date", conn, params=params)
    df["Date"] = pd.to_datetime(df["Date"])
    df["Last_seen"] = pd.to_datetime(df["Last_seen"])
    return df


def latest_scrapes(path: Path | None = None) -> dict[str, str]:
    with closing(connect(path)) as conn:
        return dict(conn.execute("SELECT source, MAX(date) FROM scrapes GROUP BY source").fetchall())


def scrape_dates(path: Path | None = None) -> dict[str, list[str]]:
    """Every day each source was scraped, oldest first."""
    out: dict[str, list[str]] = {}
    with closing(connect(path)) as conn:
        for source, date in conn.execute("SELECT source, date FROM scrapes ORDER BY source, date"):
            out.setdefault(source, []).append(date)
    return out


def stats(path: Path | None = None) -> dict[str, int]:
    with closing(connect(path)) as conn:
        return {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("laptops", "prices", "scrapes", "benchmarks")}
