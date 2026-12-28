"""AWS Lambda function that keeps the web app up to date.

Started by a schedule, it adds the new files of history/ to the database, reads the batteries of
the new laptops, rebuilds the page and saves both in the bucket. CloudFront shows the page: no
visitor ever reaches this function.

Setup: aws/README.md.
"""
import gzip
import io
import json
import logging
import re
import tempfile
from pathlib import Path

import boto3
import pandas as pd

from pc_scraping import battery, db, webapp

BUCKET_NAME = "pc-scraped"
DB_KEY = "webapp/pc_scraping.sqlite.gz"
PAGE_KEY = "site/index.html"           # the only file that CloudFront may read
BATTERY_KEY = "alerts/batteries.json"  # capacities the scraper already read for the Discord alerts
SOURCE = "comparez-malin"
MAX_BATTERY_PAGES = 300                # product pages read per run

logger = logging.getLogger()
logger.setLevel(logging.INFO)

HISTORY_FILE = re.compile(r"history/laptops_(\d{4}-\d{2}-\d{2})\.csv\.gz")


def lambda_handler(event, context):
    s3 = boto3.client("s3")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "pc_scraping.sqlite"
        # No database is an error: starting from an empty one would lose the price history.
        path.write_bytes(gzip.decompress(s3.get_object(Bucket=BUCKET_NAME, Key=DB_KEY)["Body"].read()))

        days = db.import_snapshots(new_days(s3, path), SOURCE, path)["days"]
        batteries = add_batteries(s3, path)
        page = webapp.build(Path(folder) / "site", path).read_bytes()

        s3.put_object(Bucket=BUCKET_NAME, Key=DB_KEY, Body=gzip.compress(path.read_bytes(), 6))
        s3.put_object(Bucket=BUCKET_NAME, Key=PAGE_KEY, Body=gzip.compress(page, 9), ContentEncoding="gzip",
                      ContentType="text/html; charset=utf-8", CacheControl="public, max-age=3600")
    logger.info(f"{days} new days, {batteries} new batteries, page of {len(page) / 1e6:.1f} MB saved.")
    return {"days": days, "batteries": batteries}


def new_days(s3, path):
    """(date, laptops) of the history files that are not in the database yet."""
    known = db.scraped_days(SOURCE, path)
    for listing in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET_NAME, Prefix="history/"):
        for item in listing.get("Contents", []):
            found = HISTORY_FILE.fullmatch(item["Key"])
            if found and found[1] not in known:
                raw = s3.get_object(Bucket=BUCKET_NAME, Key=item["Key"])["Body"].read()
                df = pd.read_csv(io.BytesIO(gzip.decompress(raw)))
                yield found[1], df[df["PC_url"].astype(str).str.startswith("http")]


def add_batteries(s3, path):
    """A missing battery only leaves "unknown" on the page, so no problem here stops the update."""
    found = 0
    try:
        known = json.loads(s3.get_object(Bucket=BUCKET_NAME, Key=BATTERY_KEY)["Body"].read())
        missing = db.laptops_without_battery(SOURCE, battery.RECHECK_DAYS, path)
        ready = {i: float(known[url]) for i, url in missing if known.get(url)}
        db.save_batteries(ready, path)
        found += len(ready)
    except Exception as e:
        logger.warning(f"Batteries of the alerts not read: {type(e).__name__}")
    try:
        found += battery.update(limit=MAX_BATTERY_PAGES, path=path)
    except Exception as e:
        logger.warning(f"Batteries not read on the site: {type(e).__name__}: {e}")
    return found
