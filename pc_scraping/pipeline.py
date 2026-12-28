"""High-level actions: scrape, store, load, merge, score."""
from __future__ import annotations

import logging
import re

import pandas as pd

from . import battery, benchmarks, config, db, laptops, ledenicheur, notebookcheck, scoring, storage

log = logging.getLogger(__name__)

LAPTOP_SOURCES = {
    "comparez-malin": laptops.scrape_laptops,
    "ledenicheur": ledenicheur.scrape_laptops,
}


def _passmark(kind, scrape):
    return lambda: {kind: scrape()}


# label -> scraper returning {benchmark kind: DataFrame}
BENCH_SOURCES = {
    "PassMark CPU": _passmark("passmark_cpu", benchmarks.scrape_cpu_bench),
    "PassMark GPU": _passmark("passmark_gpu", benchmarks.scrape_gpu_bench),
    "PassMark CPU single-thread": _passmark("passmark_cpu_single", benchmarks.scrape_cpu_single_bench),
    "PassMark CPU efficiency": _passmark("passmark_cpu_eff", benchmarks.scrape_cpu_eff_bench),
    "Notebookcheck GPU": notebookcheck.scrape_gpu,
    "Notebookcheck CPU": notebookcheck.scrape_cpu,
}
BENCH_KINDS = ["passmark_cpu", "passmark_gpu", "passmark_cpu_single", "passmark_cpu_eff",
               "nbc_gpu_timespy", "nbc_gpu_rating", "nbc_cpu_multi", "nbc_cpu_single"]


def update_laptops(sources=None, max_pages: int | None = None, workers: int = config.DEFAULT_WORKERS) -> None:
    for name in sources or LAPTOP_SOURCES:
        try:
            df = LAPTOP_SOURCES[name](max_pages=max_pages, workers=workers)
        except RuntimeError as exc:
            log.error("%s not updated: %s", name, exc)
            continue
        changed = db.save_laptops(df, name)
        log.info("%s: %d laptops, %d price changes stored", name, len(df), changed)


def update_benchmarks() -> None:
    for label, scrape in BENCH_SOURCES.items():
        try:
            tables = scrape()
        except RuntimeError as exc:
            log.error("%s not updated: %s", label, exc)
            continue
        for kind, df in tables.items():
            db.save_benchmark(kind, df)
            log.info("Saved %d %s scores", len(df), kind)


def update_batteries(workers: int = config.DEFAULT_WORKERS) -> None:
    try:
        battery.update(workers)
    except RuntimeError as exc:
        log.error("Batteries not updated: %s", exc)


def import_csv_history() -> None:
    """Load the old per-day CSV snapshots into the database (oldest first)."""
    for path in storage.snapshot_files(config.LAPTOPS_DIR):
        df = storage.read_snapshot(path)
        changed = db.save_laptops(df, "comparez-malin", date=path.stem)
        log.info("%s: %d laptops, %d price changes", path.name, len(df), changed)
    for kind, folder in (("passmark_cpu", config.CPU_BENCH_DIR), ("passmark_gpu", config.GPU_BENCH_DIR)):
        files = storage.snapshot_files(folder)
        if files:
            db.save_benchmark(kind, storage.read_snapshot(files[-1]), date=files[-1].stem)
            log.info("%s: imported %s", kind, files[-1].name)


# ------------------------------------------------------------------ merging
_SKU_TOKEN = re.compile(r"[A-Z0-9][A-Z0-9.-]{6,}[A-Z0-9]")  # dots: Acer "NX.H0FEF.003"


def _sku_tokens(name) -> set[str]:
    if not isinstance(name, str):
        return set()
    tokens = set()
    for tok in _SKU_TOKEN.findall(name.upper()):
        if any(c.isdigit() for c in tok) and any(c.isalpha() for c in tok) and not re.match(r"^(I\d-|RTX|GTX|X\d[EP]-)", tok):
            tokens.add(tok)
    return tokens


def merge_sources(df: pd.DataFrame) -> pd.DataFrame:
    """Find the same laptop on several sites through its manufacturer
    reference (e.g. "TUF507RW-HN071W") and keep one row: the specs of the
    most complete listing, the price and link of the cheapest offer."""
    df = df.reset_index(drop=True).copy()
    df["Offers"] = df["Source"]
    tokens = df["Name"].map(_sku_tokens)
    # A reference must identify one listing within its source, or it is a family name.
    exploded = tokens.explode().dropna().rename("tok").to_frame().join(df["Source"])
    unique = exploded.groupby(["Source", "tok"]).filter(lambda g: len(g) == 1)
    by_token = unique.reset_index().groupby("tok")["index"].apply(list)
    groups = [ids for ids in by_token if len({df.at[i, "Source"] for i in ids}) > 1]
    if not groups:
        return df
    spec_cols = ["Screen", "Res", "CPU", "GPU", "RAM", "Memory", "OS", "Wifi"]
    drop = set()
    for ids in groups:
        ids = [i for i in ids if i not in drop]
        if len(ids) < 2:
            continue
        base = max(ids, key=lambda i: df.loc[i, spec_cols].notna().sum())
        cheapest = min(ids, key=lambda i: df.at[i, "Price"])
        offers = ", ".join(sorted({df.at[i, "Source"] for i in ids}))
        for col in ("Price", "Seller", "PC_url", "Source", "laptop_id"):
            if col in df:
                df.at[base, col] = df.at[cheapest, col]
        df.at[base, "Offers"] = offers
        if "Battery_Wh" in df and pd.isna(df.at[base, "Battery_Wh"]):
            df.at[base, "Battery_Wh"] = df.loc[ids, "Battery_Wh"].max()
        drop.update(i for i in ids if i != base)
    return df.drop(index=list(drop)).reset_index(drop=True)


# ------------------------------------------------------------------ loading
def load_benchmarks() -> dict[str, pd.DataFrame | None]:
    return {kind: db.load_benchmark(kind) for kind in BENCH_KINDS}


def load_laptops() -> pd.DataFrame:
    df = db.load_current()
    if df.empty:
        raise FileNotFoundError(f"No laptops in {config.DB_PATH}. Run `python -m pc_scraping scrape` first.")
    return merge_sources(df)


def prepared() -> pd.DataFrame:
    return scoring.prepare(load_laptops(), load_benchmarks())


def scored(weights: dict[str, float] | None = None) -> pd.DataFrame:
    return scoring.final_score(prepared(), weights)
