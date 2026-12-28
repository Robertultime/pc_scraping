"""Command line entry point: ``python -m pc_scraping --help``."""
from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import webbrowser
from pathlib import Path

import pandas as pd

from . import config, db, history, pipeline, scoring, storage, webapp

SHOW = ["Name", "Price", "Note_Finale", "Note_diff", "Confidence", "CPU", "GPU", "RAM_Go", "Offers", "PC_url"]


def _scrape(args) -> None:
    if args.battery_only:
        return pipeline.update_batteries(workers=args.workers)
    if not args.bench_only:
        pipeline.update_laptops(sources=args.source, max_pages=args.max_pages, workers=args.workers)
        if not args.max_pages:
            pipeline.update_batteries(workers=args.workers)
    if not args.laptops_only:
        pipeline.update_benchmarks()


def _print(df: pd.DataFrame) -> None:
    with pd.option_context("display.width", 220, "display.max_colwidth", 55, "display.max_columns", None):
        print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


def _best(args) -> None:
    df = scoring.best_deals(pipeline.scored(), max_price=args.max_price, min_score=args.min_score,
                            min_confidence=args.min_confidence, top=args.top,
                            include_suspicious=args.include_suspicious)
    _print(df[SHOW])


def _drops(args) -> None:
    current = pipeline.scored()
    if not args.include_suspicious:
        current = current[~current["Suspicious_price"]]
    drops = history.price_drops(current, db.load_prices(current["laptop_id"]), window_days=args.days,
                                min_drop=args.min_drop / 100, recent_days=args.recent)
    if drops.empty:
        print("No price drop found. The database needs at least two scrapes with different prices.")
        return
    drops["Drop"] = (drops["Drop"] * 100).round(1).astype(str) + " %"
    _print(drops[["Name", "Price", "Previous", "Recent_high", "Drop", "Dropped_on", "Source", "PC_url"]].head(args.top))


def _import(args) -> None:
    pipeline.import_csv_history()
    print(db.stats())


def _import_history(args) -> None:
    result = db.import_snapshots(storage.daily_snapshots(args.path), "comparez-malin")
    print(f"{result['days']} days added, {result['skipped']} already there")
    _stats(args)


def _stats(args) -> None:
    print(f"{config.DB_PATH} ({config.DB_PATH.stat().st_size / 1e6:.1f} MB)" if config.DB_PATH.exists() else "No database yet")
    for table, count in db.stats().items():
        print(f"  {table:<10} {count:>8,} rows")
    for source, date in db.latest_scrapes().items():
        print(f"  last scrape of {source}: {date}")


def _coverage(args) -> None:
    df = pipeline.prepared()
    print(f"{len(df)} laptops")
    for col in ("CPU", "GPU"):
        matched = df[f"{col}_match"].notna() | df[f"{col}_match_nbc"].notna()
        print(f"{col}: {matched.mean():.0%} matched to a benchmark "
              f"(PassMark {df[f'{col}_match'].notna().mean():.0%}, Notebookcheck {df[f'{col}_match_nbc'].notna().mean():.0%})")
        missing = df.loc[~matched, col].value_counts().head(args.top)
        if not missing.empty:
            print(f"  most common unmatched {col}s (add them to matching.{col}_OVERRIDES):")
            for name, count in missing.items():
                print(f"    {count:4d}  {name}")
    for col, label in (("CPU_ST_mark", "CPU single-thread"), ("CPU_eff_mark", "CPU efficiency")):
        print(f"{label}: {df[col].notna().mean():.0%} covered")


def _app(args) -> None:
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(config.ROOT / "app.py")], check=False)


def _web(args) -> None:
    page = webapp.build(args.out)
    print(f"{page} ({page.stat().st_size / 1e6:.1f} MB)")
    if not args.no_open:
        webbrowser.open(page.resolve().as_uri())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="pc_scraping", description="Find the laptops with the best specs for their price.")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("scrape", help="download today's laptops and benchmark scores into the database")
    p.add_argument("--source", action="append", choices=list(pipeline.LAPTOP_SOURCES),
                   help="only this laptop site (repeatable; default: all)")
    p.add_argument("--max-pages", type=int, help="stop after N listing pages (for a quick test)")
    p.add_argument("--workers", type=int, default=config.DEFAULT_WORKERS, help="parallel downloads (default %(default)s)")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--laptops-only", action="store_true")
    group.add_argument("--bench-only", action="store_true")
    group.add_argument("--battery-only", action="store_true", help="only read the batteries still unknown")
    p.set_defaults(func=_scrape)

    p = sub.add_parser("best", help="print the best deals from the latest snapshot")
    p.add_argument("--max-price", type=float)
    p.add_argument("--min-score", type=float, default=0.0)
    p.add_argument("--min-confidence", type=float, default=1.0)
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--include-suspicious", action="store_true", help="keep prices far below similar laptops")
    p.set_defaults(func=_best)

    p = sub.add_parser("drops", help="laptops whose price just fell sharply")
    p.add_argument("--min-drop", type=float, default=10, help="minimum drop in %% (default %(default)s)")
    p.add_argument("--days", type=int, default=30, help="compare with the highest price of the last N days")
    p.add_argument("--recent", type=int, default=7, help="only drops that happened in the last N days")
    p.add_argument("--top", type=int, default=30)
    p.add_argument("--include-suspicious", action="store_true", help="keep prices far below similar laptops")
    p.set_defaults(func=_drops)

    p = sub.add_parser("import-csv", help="load the old per-day CSV files into the database")
    p.set_defaults(func=_import)

    p = sub.add_parser("import-history", help="add the daily files saved by the AWS scraper to the price history")
    p.add_argument("path", type=Path, help="folder or .tar.xz archive with laptops_YYYY-MM-DD.csv(.gz) files")
    p.set_defaults(func=_import_history)

    p = sub.add_parser("stats", help="database size and last scrapes")
    p.set_defaults(func=_stats)

    p = sub.add_parser("coverage", help="show how many CPUs/GPUs were matched to a benchmark")
    p.add_argument("--top", type=int, default=15)
    p.set_defaults(func=_coverage)

    p = sub.add_parser("app", help="open the Streamlit dashboard")
    p.set_defaults(func=_app)

    p = sub.add_parser("web", help="build the web app (one HTML file, no server) and open it")
    p.add_argument("--out", help="output folder (default: site/)")
    p.add_argument("--no-open", action="store_true", help="only write the files")
    p.set_defaults(func=_web)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(message)s")
    args.func(args)
