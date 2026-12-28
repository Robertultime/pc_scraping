import pandas as pd
import pytest
from bs4 import BeautifulSoup

from pc_scraping import battery, db, pipeline, scoring


def _page(capacity):
    return BeautifulSoup(f"<table><tr><td>Capacité mAh</td><td>-</td></tr><tr><td>Capacité Wh</td><td>{capacity}</td></tr></table>", "html.parser")


@pytest.mark.parametrize("text, wh", [("90 Wh", 90), ("50,5 Wh", 50.5), ("-", None)])
def test_capacity_is_read(text, wh):
    assert battery.parse_capacity(_page(text)) == wh


@pytest.mark.parametrize("cpu, gpu, watts", [
    ("Intel Core Ultra 9 275HX (24 coeurs x 5.40 GHz)", "Nvidia RTX 5080 (mobile)", 18),
    ("Intel Core Ultra 7 258V", "Intel Arc Graphics 140V", 3.5),
    ("Intel Core i7-13700H", "Nvidia GeForce RTX 4060", 10),
    ("Apple M5 Pro", "Apple M5 Pro (18 / 20c)", 5.5),
    ("Intel N100", None, 6),
])
def test_browsing_consumption(cpu, gpu, watts):
    assert battery.browsing_watts(cpu, gpu) == watts


@pytest.fixture
def path(tmp_path):
    path = tmp_path / "test.sqlite"
    rows = [{"Name": n, "Price": 1000, "Seller": "Shop", "PC_url": f"https://shop.example/{n}", "CPU": "Intel Core Ultra 7 258V"}
            for n in ("a", "none", "down")]
    db.save_laptops(pd.DataFrame(rows), battery.SOURCE, "2026-01-01", path)
    return path


def test_pages_are_read_once_and_failures_retried(path, monkeypatch):
    pages = {"a": _page("70 Wh"), "none": _page("-"), "down": None}
    read = []

    def get(url):
        read.append(url.rsplit("/", 1)[1])
        return pages[read[-1]]

    monkeypatch.setattr(battery, "get_soup", get)
    assert battery.update(workers=1, path=path) == 1
    assert read == ["a", "none", "down"]
    read.clear()
    pages["down"] = _page("60 Wh")
    assert battery.update(workers=1, path=path) == 1
    assert read == ["down"]
    known = db.load_current(path).set_index("Name")["Battery_Wh"]
    assert known["a"] == 70 and pd.isna(known["none"]) and known["down"] == 60


def test_score_uses_the_battery_only_when_weighted(path):
    db.save_batteries({1: 70.0, 2: 35.0}, path)
    df = scoring.prepare(db.load_current(path), {k: None for k in pipeline.BENCH_KINDS}).set_index("Name")
    assert df.at["a", "Battery_h"] == 20 and df.at["none", "Battery_h"] == 10 and pd.isna(df.at["down", "Battery_h"])
    assert scoring.final_score(df)["Note_Finale"].nunique() == 1
    ranked = scoring.final_score(df, {"Note_Battery": 1})["Note_Finale"]
    assert ranked["a"] > ranked["down"] > ranked["none"]  # unknown: neither helped nor hurt


def test_merged_offer_keeps_the_known_battery():
    df = pd.DataFrame([
        {"Name": "Asus TUF507RW-HN071W", "Source": "ledenicheur", "Price": 900, "Battery_Wh": None, "laptop_id": 1, "CPU": "x", "GPU": "y"},
        {"Name": "Asus TUF507RW-HN071W 15", "Source": "comparez-malin", "Price": 950, "Battery_Wh": 90.0, "laptop_id": 2, "CPU": "x", "GPU": None},
    ]).reindex(columns=["Name", "Source", "Price", "Battery_Wh", "laptop_id", "Screen", "Res", "CPU", "GPU", "RAM", "Memory", "OS", "Wifi"])
    [row] = pipeline.merge_sources(df).to_dict("records")
    assert row["Battery_Wh"] == 90 and row["Price"] == 900
