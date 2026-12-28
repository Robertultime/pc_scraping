"""The function that updates and serves the web app. Run with: python -m pytest aws/tests"""
import base64
import gzip
import importlib.util
import io
import json
import sys
import types
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from pc_scraping import battery, db

FOLDER = Path(__file__).parents[1] / "webapp"
VISIT = {"rawPath": "/", "requestContext": {"http": {"method": "GET"}}}


def load(name):
    spec = importlib.util.spec_from_file_location(f"webapp_{name}", FOLDER / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class S3:
    def __init__(self):
        self.files = {}

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.files[Key])}

    def put_object(self, Bucket, Key, Body):
        self.files[Key] = Body

    def get_paginator(self, _name):
        def paginate(Bucket, Prefix):
            keys = sorted(k for k in self.files if k.startswith(Prefix))
            return [{"Contents": [{"Key": k}]} for k in keys] or [{}]
        return types.SimpleNamespace(paginate=paginate)

    def add_day(self, date, prices):
        df = pd.DataFrame({
            "PC": [f"PC {i}" for i in range(len(prices))], "Price": prices, "Seller": "Shop",
            "PC_url": [f"https://site/{i}" for i in range(len(prices))],
            "CPU": "Intel Core i7-13700H", "GPU": "NVIDIA GeForce RTX 4060", "RAM": "16 Go", "Storage": "512 Go",
            "Screen": '15.6"', "OS": "Windows 11"})
        self.files[f"history/laptops_{date}.csv.gz"] = gzip.compress(df.to_csv(index=False).encode())


@pytest.fixture
def s3(monkeypatch, tmp_path):
    s3 = S3()
    monkeypatch.setitem(sys.modules, "boto3", types.SimpleNamespace(client=lambda _name: s3))
    empty = tmp_path / "start.sqlite"
    db.connect(empty).close()
    s3.files["webapp/pc_scraping.sqlite.gz"] = gzip.compress(empty.read_bytes())
    return s3


@pytest.fixture
def function(s3, monkeypatch):
    monkeypatch.setattr(battery, "update", lambda **_: 0)
    return load("lambda_function")


def stored(s3, tmp_path):
    path = tmp_path / "read.sqlite"
    path.write_bytes(gzip.decompress(s3.files["webapp/pc_scraping.sqlite.gz"]))
    return path


def test_update_adds_only_the_new_days(s3, function, tmp_path):
    s3.add_day("2026-12-27", [1000, 1500])
    assert function.lambda_handler({}, None)["days"] == 1
    s3.add_day("2026-12-28", [900, 1500])
    s3.files["history/other.txt"] = b"not a day"
    assert function.lambda_handler({}, None)["days"] == 1
    assert function.lambda_handler({}, None)["days"] == 0
    prices = db.load_prices(path=stored(s3, tmp_path))
    assert sorted(prices["Price"]) == [900, 1000, 1500]


def test_update_reuses_the_batteries_of_the_alerts(s3, function, tmp_path):
    s3.add_day("2026-12-28", [1000, 1500])
    s3.files["alerts/batteries.json"] = json.dumps({"https://site/0": 76, "https://site/1": None}).encode()
    assert function.lambda_handler({}, None)["batteries"] == 1
    assert len(db.laptops_without_battery("comparez-malin", 30, stored(s3, tmp_path))) == 1


def test_battery_problem_does_not_stop_the_update(s3, function, monkeypatch):
    def fail(**_):
        raise RuntimeError("no product page could be loaded")
    monkeypatch.setattr(battery, "update", fail)
    s3.add_day("2026-12-28", [1000])
    assert function.lambda_handler({}, None) == {"days": 1, "batteries": 0}


def test_missing_database_stops_the_update(s3, function):
    del s3.files["webapp/pc_scraping.sqlite.gz"]
    s3.add_day("2026-12-28", [1000])
    with pytest.raises(KeyError):
        function.lambda_handler({}, None)
    assert not any(k.startswith("webapp/") for k in s3.files)


def test_visit_returns_the_page(s3, function):
    s3.add_day("2026-12-28", [1234])
    function.lambda_handler({}, None)
    before = dict(s3.files)
    answer = function.lambda_handler(VISIT, None)
    page = gzip.decompress(base64.b64decode(answer["body"])).decode()
    assert answer["statusCode"] == 200 and answer["headers"]["Content-Encoding"] == "gzip"
    assert "1234" in page and page.lstrip().lower().startswith("<!doctype html>")
    assert s3.files == before  # a visitor changes nothing


def test_other_addresses_are_not_found(function):
    assert function.lambda_handler({**VISIT, "rawPath": "/favicon.ico"}, None)["statusCode"] == 404


def test_visits_are_limited_per_day(s3, function, monkeypatch):
    s3.files["webapp/index.html.gz"] = gzip.compress(b"page")
    monkeypatch.setattr(function, "VIEWS_PER_DAY", 2)
    assert [function.lambda_handler(VISIT, None)["statusCode"] for _ in range(3)] == [200, 200, 429]
    function.views["day"] = None  # the next day
    assert function.lambda_handler(VISIT, None)["statusCode"] == 200


def test_package_holds_the_code_and_the_page(tmp_path):
    out = load("package").package(tmp_path)
    names = set(zipfile.ZipFile(out / "function.zip").namelist())
    assert {"lambda_function.py", "pc_scraping/webapp.py", "web/index.html", "web/logic.js"} <= names
    assert gzip.decompress((out / "pc_scraping.sqlite.gz").read_bytes()).startswith(b"SQLite format 3")
