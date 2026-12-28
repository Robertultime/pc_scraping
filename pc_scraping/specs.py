"""Turn the raw spec strings of a listing into numbers.

Every parser returns NaN/None instead of raising when a string does not
match, so one odd product can no longer crash the whole pipeline.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

_RES = re.compile(r"(\d{3,4})\s*x\s*(\d{3,4})")
_RAM = re.compile(r"(\d+)\s*Go\s*([A-Za-z0-9]+)?\s*-?\s*(\d+)?\s*(?:MHz)?", re.I)
_STORAGE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(Go|To)", re.I)
_SCREEN_SIZE = re.compile(r"(\d+(?:[.,]\d+)?)\s*\"")
_HZ = re.compile(r"(\d+)\s*Hz", re.I)
_PANELS = ["Mini-LED", "OLED", "IPS", "VA", "TN"]


def _s(value) -> str:
    return value if isinstance(value, str) else ""


def parse_resolution(text) -> dict:
    text = _s(text)
    m = _RES.search(text)
    quality = re.sub(r"^Résolution\s*", "", text[: m.start()] if m else "").strip() or None
    w, h = (int(m.group(1)), int(m.group(2))) if m else (np.nan, np.nan)
    return {"Res_qual": quality, "Res_w": w, "Res_h": h}


def parse_ram(text) -> dict:
    m = _RAM.search(_s(text))
    if not m:
        return {"RAM_Go": np.nan, "RAM_tech": None, "RAM_frq": np.nan}
    return {
        "RAM_Go": int(m.group(1)),
        "RAM_tech": m.group(2),
        "RAM_frq": int(m.group(3)) if m.group(3) else np.nan,
    }


def parse_storage(text) -> dict:
    """'1 To (SSD) + 512 Go (HDD)' -> total in Go and the first drive's type."""
    text = _s(text)
    total = 0.0
    for size, unit in _STORAGE.findall(text):
        size = float(size.replace(",", "."))
        total += size * 1000 if unit.lower() == "to" else size
    tech = re.search(r"\(([^)]*)\)", text)
    return {"Mem_Go": total or np.nan, "Mem_tech": tech.group(1).strip() if tech else None}


def parse_screen(text) -> dict:
    text = _s(text)
    size = _SCREEN_SIZE.search(text)
    hz = _HZ.search(text)
    panel = next((p for p in _PANELS if re.search(rf"\b{re.escape(p)}\b", text, re.I)), None)
    return {
        "Screen_in": float(size.group(1).replace(",", ".")) if size else np.nan,
        "Screen_Hz": int(hz.group(1)) if hz else np.nan,
        "Panel": panel,
        "Touch": "tactile" in text.lower(),
    }


def expand_specs(df: pd.DataFrame) -> pd.DataFrame:
    """Add the numeric columns parsed from the raw strings."""
    parts = [
        pd.DataFrame([parse_resolution(x) for x in df["Res"]], index=df.index),
        pd.DataFrame([parse_ram(x) for x in df["RAM"]], index=df.index),
        pd.DataFrame([parse_storage(x) for x in df["Memory"]], index=df.index),
        pd.DataFrame([parse_screen(x) for x in df["Screen"]], index=df.index),
    ]
    out = df.drop(columns=[c for p in parts for c in p.columns if c in df.columns])
    return pd.concat([out, *parts], axis=1)
