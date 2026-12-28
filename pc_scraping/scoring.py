"""Score laptops from their specs and benchmark results.

What changed compared with the old note.py, and why:

* Benchmarks are scaled on a log scale between the 2nd and 98th percentile
  of the laptops being compared. With a plain min-max, one RTX 4090 laptop
  squashed every other GPU near 0, and the scale moved every day.
* Fixed anchors for RAM, storage, resolution and screen, so a laptop's score
  does not change just because another laptop entered the listing.
* Each CPU/GPU sub-score averages two sources when both are known:
  PassMark and Notebookcheck (3DMark Time Spy, Cinebench R23), which is
  measured on real laptops and covers Apple, Snapdragon and Intel iGPUs.
* Laptops whose CPU or GPU cannot be matched are kept (they were dropped
  before). The missing score is imputed conservatively and a ``Confidence``
  column says how much of the score comes from real benchmark data.
* Value for money (``Note_diff``) compares a laptop with what its price
  usually buys *today*: the expected score is fitted on the current listing
  instead of hard-coded constants fitted on 2024 prices.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import battery, matching, specs

# Weights of each sub-score in the final score (normalised to sum to 1).
DEFAULT_WEIGHTS = {
    "Note_GPU": 20,
    "Note_CPU": 5,
    "Note_CPU_ST": 3,
    "Note_RAM": 2,
    "Note_Mem": 2,
    "Note_Res": 2,
    "Note_Screen": 2,
    "Note_Eff": 1,
    "Note_Battery": 0,  # known for about half of the laptops, so it is opt-in
}
WEIGHT_LABELS = {
    "Note_GPU": "GPU (PassMark G3D + 3DMark Time Spy)",
    "Note_CPU": "CPU multi-thread (PassMark + Cinebench R23)",
    "Note_CPU_ST": "CPU single-thread (PassMark + Cinebench R23)",
    "Note_RAM": "RAM",
    "Note_Mem": "Storage",
    "Note_Res": "Screen resolution",
    "Note_Screen": "Screen quality (panel, refresh rate)",
    "Note_Eff": "CPU efficiency (PassMark CPU Mark per watt)",
    "Note_Battery": "Battery life (estimated from the capacity)",
}
# Sub-scores that come from benchmarks; Confidence measures their coverage.
CORE = ("Note_GPU", "Note_CPU")

# Below this, a listing is an accessory (sleeve, charger), not a laptop.
MIN_PRICE = 50
# A price below this share of what laptops with the same GPU (or CPU) usually
# cost is most likely a marketplace error or a scam, e.g. an RTX 4070 laptop at 125 €.
SUSPICIOUS_PRICE_RATIO = 0.3

PANEL_SCORE = {"OLED": 1.0, "Mini-LED": 1.0, "IPS": 0.6, "VA": 0.4, "TN": 0.1}


def sigmoid(x, alpha: float, beta: float):
    return 1 / (1 + np.exp(-np.asarray(x, dtype=float) / alpha + beta))


def log_scale(values: pd.Series, low_q: float = 0.02, high_q: float = 0.98) -> pd.Series:
    """Log-transform and scale to [0, 1] between two quantiles (clipped)."""
    logs = np.log(values.where(values > 0))
    lo, hi = logs.quantile(low_q), logs.quantile(high_q)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return pd.Series(np.where(logs.notna(), 0.5, np.nan), index=values.index)
    return ((logs - lo) / (hi - lo)).clip(0, 1)


def resolution_score(w, h) -> pd.Series:
    # 1366x768 -> 0, 3840x2400 -> 1, on a log scale of the pixel count.
    pixels = pd.Series(w, dtype=float) * pd.Series(h, dtype=float)
    lo, hi = np.log(1366 * 768), np.log(3840 * 2400)
    return ((np.log(pixels) - lo) / (hi - lo)).clip(0, 1)


def screen_score(df: pd.DataFrame) -> pd.Series:
    panel = df["Panel"].map(PANEL_SCORE).fillna(0.4)
    refresh = ((df["Screen_Hz"].fillna(60) - 60) / (165 - 60)).clip(0, 1)
    return 0.5 * panel + 0.5 * refresh


def _bench_lookup(bench: pd.DataFrame | None) -> dict[str, float]:
    if bench is None or bench.empty:
        return {}
    return dict(zip(bench["Name"], bench["Note"]))


# (raw column, benchmark kind, matcher, column holding the matched name)
SOURCES = [
    ("CPU_mark", "passmark_cpu", matching.match_cpus, "CPU_match"),
    ("CPU_ST_mark", "passmark_cpu_single", matching.match_cpus, None),
    ("CPU_eff_mark", "passmark_cpu_eff", matching.match_cpus, None),
    ("GPU_mark", "passmark_gpu", matching.match_gpus, "GPU_match"),
    ("GPU_timespy", "nbc_gpu_timespy", matching.match_gpus, "GPU_match_nbc"),
    ("GPU_nbc_rating", "nbc_gpu_rating", matching.match_gpus, "GPU_match_nbc_rating"),
    ("CPU_r23", "nbc_cpu_multi", matching.match_cpus, "CPU_match_nbc"),
    ("CPU_r23_st", "nbc_cpu_single", matching.match_cpus, None),
]
# Sub-score -> raw columns averaged into it (after scaling each one).
COMPONENTS = {
    "Note_GPU": ["GPU_mark", "GPU_timespy", "GPU_nbc_rating"],
    "Note_CPU": ["CPU_mark", "CPU_r23"],
    "Note_CPU_ST": ["CPU_ST_mark", "CPU_r23_st"],
    "Note_Eff": ["CPU_eff_mark"],
}


def attach_benchmarks(df: pd.DataFrame, benches: dict[str, pd.DataFrame | None]) -> pd.DataFrame:
    """Add matched benchmark names and raw scores from every available source."""
    df = df.copy()
    for col, kind, matcher, name_col in SOURCES:
        bench = benches.get(kind)
        lookup = _bench_lookup(bench)
        component = "CPU" if matcher is matching.match_cpus else "GPU"
        names = matcher(df[component], list(lookup)) if lookup else pd.Series(None, index=df.index, dtype="object")
        df[col] = names.map(lookup).astype(float)
        if name_col:
            df[name_col] = names
    # One column saying which Notebookcheck GPU entry was used, if any.
    if "GPU_match_nbc_rating" in df:
        df["GPU_match_nbc"] = df["GPU_match_nbc"].fillna(df.pop("GPU_match_nbc_rating"))
    return df


_DGPU = r"(?:GeForce\s+)?(?:RTX|GTX)\s*(?:PRO\s+)?A?\d{3,4}(?:\s*Ti)?|Radeon\s+RX\s*\d{4}[A-Z]*|Arc\s+[AB]\d{3}M?"
_DGPU_IN_NAME = re.compile(rf"\b({_DGPU})\b", re.I)
_DGPU_ANY = re.compile(rf"\b(?:{_DGPU})\b", re.I)
# Values some listings put in the GPU field that are clearly wrong for a modern laptop.
_BOGUS_GPU = re.compile(r"\bGMA\b|^Non inclus$", re.I)
_APPLE_CHIP = re.compile(r"\b(M\d)(?:\s*(Pro|Max|Ultra))?\b")


def _cpu_key(cpu) -> frozenset | None:
    toks = matching._model_tokens(matching._tokens(matching.clean_cpu_name(cpu)))
    return frozenset(toks) if toks else None


def fill_missing_gpu(df: pd.DataFrame) -> pd.DataFrame:
    """Some listings (mostly Ledenicheur) leave the GPU empty. Take a
    dedicated GPU from the model name, else the integrated GPU that other
    listings give for the same CPU, else the GPU of an Apple chip."""
    df = df.copy()
    df.loc[df["GPU"].astype(str).str.contains(_BOGUS_GPU), "GPU"] = None
    missing = df["GPU"].isna() | (df["GPU"].astype(str).str.strip() == "")
    from_name = df.loc[missing, "Name"].astype(str).str.extract(_DGPU_IN_NAME, expand=False)
    df.loc[missing, "GPU"] = from_name
    # Integrated GPU learned from the listings that state it: laptops with the
    # same CPU and no dedicated GPU (comparez-malin always gives the GPU).
    key = df["CPU"].map(_cpu_key)
    integrated = df["GPU"].notna() & ~df["GPU"].astype(str).str.contains(_DGPU_ANY)
    igpu = df[integrated & key.notna()].groupby(key[integrated & key.notna()])["GPU"].agg(lambda g: g.mode().iat[0])
    still = df["GPU"].isna()
    df.loc[still, "GPU"] = key[still].map(igpu)
    still = df["GPU"].isna() & df["CPU"].astype(str).str.contains(r"Apple|^M\d", regex=True)
    apple = df.loc[still, "CPU"].astype(str).str.extract(_APPLE_CHIP)
    df.loc[still, "GPU"] = ("Apple " + apple[0] + (" " + apple[1]).fillna("") + " GPU").where(apple[0].notna())
    return df


def combine(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    """Scale each source, then average the sources a laptop has."""
    scaled = pd.concat([log_scale(df[c]) for c in columns if c in df], axis=1)
    return scaled.mean(axis=1, skipna=True) if not scaled.empty else pd.Series(np.nan, index=df.index)


def sub_scores(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for note, columns in COMPONENTS.items():
        df[note] = combine(df, columns)
    df["Note_RAM"] = sigmoid(df["RAM_Go"], 7, 2.5)
    df["Note_Mem"] = sigmoid(df["Mem_Go"], 170, 2.5)
    df["Note_Res"] = resolution_score(df["Res_w"], df["Res_h"])
    df["Note_Screen"] = screen_score(df)
    capacity = df["Battery_Wh"] if "Battery_Wh" in df else pd.Series(np.nan, index=df.index)
    df["Battery_h"] = battery.estimated_hours(df.assign(Battery_Wh=capacity))
    df["Note_Battery"] = (np.log(df["Battery_h"] / 3) / np.log(24 / 3)).clip(0, 1)

    df["Confidence"] = df[list(CORE)].notna().mean(axis=1)
    # Unmatched GPUs are almost always basic integrated graphics: impute low.
    # Other missing values get the median so they neither help nor hurt.
    df["Note_GPU"] = df["Note_GPU"].fillna(df["Note_GPU"].quantile(0.1))
    for col in DEFAULT_WEIGHTS:
        if col != "Note_GPU":
            df[col] = df[col].fillna(df[col].median())
    return df.fillna({c: 0 for c in DEFAULT_WEIGHTS})


def expected_score(price: pd.Series, score: pd.Series, bins: int = 20) -> pd.Series:
    """What the market usually gives for a price: rolling median of the
    score along price quantiles, forced to be non-decreasing."""
    valid = price.notna() & score.notna()
    if valid.sum() < 5:
        return pd.Series(score.median(), index=price.index)
    q = np.unique(np.quantile(price[valid], np.linspace(0, 1, bins + 1)))
    cut = pd.cut(price[valid], q, include_lowest=True)
    grouped = pd.DataFrame({"p": price[valid], "s": score[valid], "bin": cut}).groupby("bin", observed=True)
    centers = grouped["p"].median().to_numpy()
    medians = np.maximum.accumulate(grouped["s"].median().to_numpy())
    return pd.Series(np.interp(price, centers, medians), index=price.index)


def final_score(df: pd.DataFrame, weights: dict[str, float] | None = None) -> pd.DataFrame:
    weights = pd.Series(weights or DEFAULT_WEIGHTS, dtype=float)
    weights = weights[weights > 0]
    df = df.copy()
    if weights.empty:
        df["Note_Finale"] = 0.0
    else:
        df["Note_Finale"] = (df[weights.index] * (weights / weights.sum())).sum(axis=1)
    df["Expected"] = expected_score(df["Price"], df["Note_Finale"])
    df["Note_diff"] = df["Note_Finale"] - df["Expected"]
    return df


def prepare(laptops: pd.DataFrame, benches: dict[str, pd.DataFrame | None]) -> pd.DataFrame:
    """Everything that does not depend on the weights (cache this one)."""
    df = laptops.dropna(subset=["Price"])
    df = df[df["Price"] >= MIN_PRICE]
    # Same offer page seen twice: keep the cheapest.
    df = df.sort_values("Price").drop_duplicates("PC_url").reset_index(drop=True)
    df = specs.expand_specs(fill_missing_gpu(df))
    df = attach_benchmarks(df, benches)
    return flag_suspicious_prices(sub_scores(df))


def flag_suspicious_prices(df: pd.DataFrame, min_peers: int = 5) -> pd.DataFrame:
    """Add ``Price_vs_peers`` and ``Suspicious_price``.

    Peers are fully benchmarked laptops with a similar GPU *and* CPU score
    (fine bands first, then coarser ones). Only fully benchmarked laptops are
    compared: an imputed score would put them among the wrong peers."""
    df = df.copy()
    matched = df["Confidence"] >= 1 if "Confidence" in df else pd.Series(True, index=df.index)
    ratio = pd.Series(np.nan, index=df.index)
    for k in (10, 5, 3):
        band = (df["Note_GPU"] * k).round().astype(str) + "/" + (df["Note_CPU"] * k).round().astype(str)
        ref = df.loc[matched, "Price"].groupby(band[matched])
        median, size = band.map(ref.median()), band.map(ref.size())
        ratio = ratio.fillna((df["Price"] / median).where(matched & (size >= min_peers)))
    df["Price_vs_peers"] = ratio
    df["Suspicious_price"] = ratio < SUSPICIOUS_PRICE_RATIO
    return df


def score(laptops, benches, weights=None) -> pd.DataFrame:
    return final_score(prepare(laptops, benches), weights)


def best_deals(scored: pd.DataFrame, max_price: float | None = None, min_score: float = 0.0,
               min_confidence: float = 1.0, top: int | None = 20, include_suspicious: bool = False) -> pd.DataFrame:
    """Laptops that give the most score above what their price usually buys.

    The old get_best_pc() had an operator-precedence bug
    (``Price <= 1500 | (...)`` is ``Price <= (1500 | ...)``) and a hard
    threshold that returned an empty table on the current data.
    """
    mask = (scored["Note_Finale"] >= min_score) & (scored["Confidence"] >= min_confidence)
    if not include_suspicious and "Suspicious_price" in scored:
        mask &= ~scored["Suspicious_price"]
    if max_price is not None:
        mask &= scored["Price"] <= max_price
    out = scored[mask].sort_values("Note_diff", ascending=False)
    return out.head(top) if top else out
