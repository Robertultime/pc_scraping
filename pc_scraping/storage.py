"""Daily CSV snapshots: one file per day named YYYY-MM-DD.csv."""
from __future__ import annotations

import datetime as dt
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


def save_snapshot(df: pd.DataFrame, folder: Path, date: dt.date | None = None) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{(date or dt.date.today()).isoformat()}.csv"
    df.to_csv(path, index=False)
    return path


def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Older snapshots were written with the pandas index as the first column.
    if df.columns[0].startswith("Unnamed"):
        df = df.drop(columns=df.columns[0])
    return df


def load_latest(folder: Path) -> pd.DataFrame:
    files = snapshot_files(folder)
    if not files:
        raise FileNotFoundError(f"No snapshot found in {folder}. Run `python -m pc_scraping scrape` first.")
    return _read(files[-1])


def load_history(folder: Path) -> pd.DataFrame:
    """All snapshots stacked, with a ``Date`` column."""
    frames = []
    for path in snapshot_files(folder):
        df = _read(path)
        df["Date"] = pd.to_datetime(path.stem)
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
