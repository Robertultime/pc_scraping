"""Per-day CSV snapshots, old ones and those of the AWS scraper. Only used to import them into the database."""
from __future__ import annotations

import gzip
import io
import re
import tarfile
from collections.abc import Iterator
from pathlib import Path

import pandas as pd

_DATE_FILE = re.compile(r"^\d{4}-\d{2}-\d{2}\.csv$")


def snapshot_files(folder: Path) -> list[Path]:
    """Dated snapshot files in ``folder``, oldest first. Other files are ignored."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and _DATE_FILE.match(p.name))


def read_snapshot(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Old snapshots were written with the pandas index as the first column.
    if df.columns[0].startswith("Unnamed"):
        df = df.drop(columns=df.columns[0])
    return df


_DAILY = re.compile(r"laptops_(\d{4}-\d{2}-\d{2})\.csv(\.gz)?$")


def daily_snapshots(path: Path) -> Iterator[tuple[str, pd.DataFrame]]:
    """(date, laptops) of every ``laptops_YYYY-MM-DD.csv`` or ``.csv.gz`` in a folder or a
    tar archive, oldest first. These are the files that the AWS scraper writes. An
    archive is read in place; nothing is extracted to disk."""
    path = Path(path)
    if path.is_dir():
        files = {m[1]: (f, m[2]) for f in sorted(path.rglob("*.csv*")) if (m := _DAILY.search(f.name))}
        for date, (file, gz) in sorted(files.items()):
            yield date, _read_daily(file, gz)
        return
    with tarfile.open(path) as tar:
        # In archive order, since jumping around in a compressed archive restarts it each time.
        raw = {m[1]: (tar.extractfile(f).read(), m[2]) for f in tar if f.isfile() and (m := _DAILY.search(f.name))}
    for date in sorted(raw):
        data, gz = raw.pop(date)
        yield date, _read_daily(io.BytesIO(gzip.decompress(data) if gz else data), None)


def _read_daily(source, gz) -> pd.DataFrame:
    df = pd.read_csv(source, compression="gzip" if gz else None)
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    return df[df["PC_url"].astype(str).str.startswith("http")]
