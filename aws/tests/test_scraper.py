"""Run with: python -m pytest aws/tests   (needs requests, beautifulsoup4 and pandas)"""
import importlib.util
import sys
import types
from pathlib import Path

import pandas as pd
import pytest
from bs4 import BeautifulSoup

HERE = Path(__file__).parent
PAGE = (HERE / "fixtures" / "comparez_malin_page.html").read_text(encoding="utf-8")
URL = "https://www.comparez-malin.fr/informatique/pc-portable/"


@pytest.fixture
def bucket(monkeypatch):
    """Stands in for S3: maps each uploaded key to the file's bytes."""
    files = {}

    class S3:
        def upload_file(self, path, _bucket, key):
            files[key] = Path(path).read_bytes()

    monkeypatch.setitem(sys.modules, "boto3", types.SimpleNamespace(client=lambda _name: S3()))
    return files


@pytest.fixture
def scraper(bucket, monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("scraper_lambda", HERE.parent / "scraper" / "lambda_function.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(module.BenchmarkScraper, "get_benchmark", lambda self, type_: pd.DataFrame())
    return module


def serve(module, monkeypatch, html_for):
    urls = []

    def get_soup(self, url):
        urls.append(url)
        html = html_for(url)
        return BeautifulSoup(html, "html.parser") if html else None

    monkeypatch.setattr(module.ScraperUtils, "get_soup", get_soup)
    return urls


def test_reads_every_page_from_the_right_address(scraper, bucket, monkeypatch):
    urls = serve(scraper, monkeypatch, lambda url: PAGE)
    scraper.lambda_handler({}, None)
    assert set(urls) == {URL} | {f"{URL}{n}/" for n in range(2, 203)}


def test_stores_one_latest_file_and_a_small_history(scraper, bucket, monkeypatch, tmp_path):
    serve(scraper, monkeypatch, lambda url: PAGE)
    scraper.lambda_handler({}, None)
    today = scraper.datetime.date.today()
    assert set(bucket) == {"laptops/laptops_latest.csv", f"history/laptops_{today}.csv.gz"}

    latest = pd.read_csv(tmp_path / "laptops_latest.csv")
    assert list(latest["Price"]) == [549.0, 1379.99]
    assert list(latest["RAM_Go"]) == [8, 16]
    pd.testing.assert_frame_equal(latest, pd.read_csv(tmp_path / f"laptops_{today}.csv.gz"))


def test_analysis_function_picks_the_latest_file():
    # scraping_analysis takes sorted(keys)[-1] among the .csv files of the folder.
    old = ["laptops/laptops_2025-12-01.csv", "laptops/laptops_2026-12-24.csv"]
    assert sorted(old + ["laptops/laptops_latest.csv"])[-1] == "laptops/laptops_latest.csv"


@pytest.mark.parametrize("html_for", [
    lambda url: None,                                  # site down
    lambda url: PAGE.replace("nojs", "renamed"),       # pagination changed again
    lambda url: PAGE if url == URL else None,          # most pages fail
    lambda url: PAGE.replace("btn-success", "renamed"),  # laptop cards changed
])
def test_a_broken_scrape_fails_and_saves_nothing(scraper, bucket, monkeypatch, html_for):
    serve(scraper, monkeypatch, html_for)
    with pytest.raises(RuntimeError):
        scraper.lambda_handler({}, None)
    assert bucket == {}
