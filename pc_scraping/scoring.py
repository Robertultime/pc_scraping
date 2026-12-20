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

import numpy as np
import pandas as pd

from . import matching, specs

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
}
# Sub-scores that come from benchmarks; Confidence measures their coverage.
CORE = ("Note_GPU", "Note_CPU")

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
    ("CPU_r23", "nbc_cpu_multi", matching.match_cpus, "CPU_match_nbc"),
    ("CPU_r23_st", "nbc_cpu_single", matching.match_cpus, None),
]
# Sub-score -> raw columns averaged into it (after scaling each one).
COMPONENTS = {
    "Note_GPU": ["GPU_mark", "GPU_timespy"],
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
    df = df[df["Price"] > 0]
    # Same offer page seen twice: keep the cheapest.
    df = df.sort_values("Price").drop_duplicates("PC_url").reset_index(drop=True)
    df = specs.expand_specs(df)
    df = attach_benchmarks(df, benches)
    return sub_scores(df)


def score(laptops, benches, weights=None) -> pd.DataFrame:
    return final_score(prepare(laptops, benches), weights)


def best_deals(scored: pd.DataFrame, max_price: float | None = None, min_score: float = 0.0,
               min_confidence: float = 1.0, top: int | None = 20) -> pd.DataFrame:
    """Laptops that give the most score above what their price usually buys.

    The old get_best_pc() had an operator-precedence bug
    (``Price <= 1500 | (...)`` is ``Price <= (1500 | ...)``) and a hard
    threshold that returned an empty table on the current data.
    """
    mask = (scored["Note_Finale"] >= min_score) & (scored["Confidence"] >= min_confidence)
    if max_price is not None:
        mask &= scored["Price"] <= max_price
    out = scored[mask].sort_values("Note_diff", ascending=False)
    return out.head(top) if top else out
