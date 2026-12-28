"""AWS Lambda function that keeps the web app up to date and serves it.

* Started by a schedule: adds the new files of history/ to the database, reads the batteries of
  the new laptops, rebuilds the page and saves both in the bucket.
* Called through its function URL: returns the page. It is public.

Setup and settings: aws/README.md.
"""
import base64
import datetime as dt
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
PAGE_KEY = "webapp/index.html.gz"
BATTERY_KEY = "alerts/batteries.json"  # capacities the scraper already read for the Discord alerts
SOURCE = "comparez-malin"
MAX_BATTERY_PAGES = 300                # product pages read per run
VIEWS_PER_DAY = 500                    # per running copy of the function

logger = logging.getLogger()
logger.setLevel(logging.INFO)

HISTORY_FILE = re.compile(r"history/laptops_(\d{4}-\d{2}-\d{2})\.csv\.gz")
HEADERS = {
    "Content-Type": "text/html; charset=utf-8",
    "Cache-Control": "public, max-age=3600",
    "X-Content-Type-Options": "nosniff",
}
views = {"day": None, "count": 0}


def lambda_handler(event, context):
    if "requestContext" in event:
        return serve(event)
    return update()


# --- PAGE ---

def serve(event):
    """The page is public, so a robot could load it all day: past VIEWS_PER_DAY, it gets a short refusal."""
    if event.get("rawPath", "/") != "/":
        return text(404, "Not found")
    today = dt.date.today()
    if views["day"] != today:
        views.update(day=today, count=0)
    views["count"] += 1
    if views["count"] > VIEWS_PER_DAY:
        return text(429, "Trop de visites aujourd'hui, reviens demain.")
    page = boto3.client("s3").get_object(Bucket=BUCKET_NAME, Key=PAGE_KEY)["Body"].read()
    # Compressed, the page is far below Lambda's limit of 6 MB per answer. Every browser accepts gzip.
    return {"statusCode": 200, "headers": {**HEADERS, "Content-Encoding": "gzip"},
            "body": base64.b64encode(page).decode(), "isBase64Encoded": True}


def text(status, message):
    return {"statusCode": status, "headers": {"Content-Type": "text/plain; charset=utf-8"}, "body": message}


# --- DAILY UPDATE ---

def update():
    s3 = boto3.client("s3")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "pc_scraping.sqlite"
        # No database is an error: starting from an empty one would lose the price history.
        path.write_bytes(gzip.decompress(s3.get_object(Bucket=BUCKET_NAME, Key=DB_KEY)["Body"].read()))

        days = db.import_snapshots(new_days(s3, path), SOURCE, path)["days"]
        batteries = add_batteries(s3, path)
        page = webapp.build(Path(folder) / "site", path).read_bytes()

        save(s3, DB_KEY, path.read_bytes())
        save(s3, PAGE_KEY, page)
    logger.info(f"{days} new days, {batteries} new batteries, page of {len(page) / 1e6:.1f} MB saved.")
    return {"days": days, "batteries": batteries}


def save(s3, key, data):
    s3.put_object(Bucket=BUCKET_NAME, Key=key, Body=gzip.compress(data, 6))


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
