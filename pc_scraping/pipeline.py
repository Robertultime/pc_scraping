"""High-level actions: refresh the data, load it, score it."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

from . import benchmarks, config, laptops, scoring, storage

log = logging.getLogger(__name__)

BENCH_SOURCES = {
    "CPU": (benchmarks.scrape_cpu_bench, config.CPU_BENCH_DIR),
    "GPU": (benchmarks.scrape_gpu_bench, config.GPU_BENCH_DIR),
    "CPU single-thread": (benchmarks.scrape_cpu_single_bench, config.CPU_SINGLE_DIR),
    "CPU efficiency": (benchmarks.scrape_cpu_eff_bench, config.CPU_EFF_DIR),
}


def update_laptops(max_pages: int | None = None, workers: int = config.DEFAULT_WORKERS) -> pd.DataFrame:
    df = laptops.scrape_laptops(max_pages=max_pages, workers=workers)
    path = storage.save_snapshot(df, config.LAPTOPS_DIR)
    log.info("Saved %d laptops to %s", len(df), path)
    return df


def update_benchmarks() -> None:
    for label, (scrape, folder) in BENCH_SOURCES.items():
        try:
            df = scrape()
        except RuntimeError as exc:
            log.error("%s benchmark not updated: %s", label, exc)
            continue
        path = storage.save_snapshot(df, folder)
        log.info("Saved %d %s scores to %s", len(df), label, path)


@dataclass
class Dataset:
    laptops: pd.DataFrame
    cpu: pd.DataFrame
    gpu: pd.DataFrame
    cpu_single: pd.DataFrame | None
    cpu_eff: pd.DataFrame | None


def _optional(folder) -> pd.DataFrame | None:
    try:
        return storage.load_latest(folder)
    except FileNotFoundError:
        return None


def load_dataset() -> Dataset:
    return Dataset(
        laptops=storage.load_latest(config.LAPTOPS_DIR),
        cpu=storage.load_latest(config.CPU_BENCH_DIR),
        gpu=storage.load_latest(config.GPU_BENCH_DIR),
        cpu_single=_optional(config.CPU_SINGLE_DIR),
        cpu_eff=_optional(config.CPU_EFF_DIR),
    )


def prepared(ds: Dataset | None = None) -> pd.DataFrame:
    ds = ds or load_dataset()
    return scoring.prepare(ds.laptops, ds.cpu, ds.gpu, ds.cpu_single, ds.cpu_eff)


def scored(weights: dict[str, float] | None = None) -> pd.DataFrame:
    return scoring.final_score(prepared(), weights)
