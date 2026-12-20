"""Old per-day CSV snapshots (YYYY-MM-DD.csv). Only used to import them into the database."""
from __future__ import annotations

import re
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
