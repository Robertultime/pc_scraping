import pandas as pd
import pytest

from pc_scraping import db, history, pipeline


def _offer(url, price, name="Laptop", seller="Shop"):
    return {"Name": name, "Price": price, "Seller": seller, "PC_url": url, "CPU": "Intel Core i5-13420H", "GPU": None,
            "Screen": None, "Res": None, "RAM": "16 Go", "Memory": "512 Go (SSD)", "OS": None, "Wifi": None, "Img_url": None}


@pytest.fixture
def path(tmp_path):
    return tmp_path / "test.sqlite"


def test_prices_are_stored_only_when_they_change(path):
    assert db.save_laptops(pd.DataFrame([_offer("a", 1000), _offer("b", 500)]), "s", "2026-01-01", path) == 2
    assert db.save_laptops(pd.DataFrame([_offer("a", 1000), _offer("b", 500)]), "s", "2026-01-02", path) == 0
    assert db.save_laptops(pd.DataFrame([_offer("a", 800)]), "s", "2026-01-03", path) == 1
    assert db.stats(path)["prices"] == 3


def test_current_listing_is_the_latest_scrape(path):
    db.save_laptops(pd.DataFrame([_offer("a", 1000), _offer("b", 500)]), "s", "2026-01-01", path)
    db.save_laptops(pd.DataFrame([_offer("a", 900)]), "s", "2026-01-02", path)
    current = db.load_current(path)
    assert current["PC_url"].tolist() == ["a"]  # "b" is gone
    assert current["Price"].tolist() == [900]


def test_zero_prices_are_ignored(path):
    db.save_laptops(pd.DataFrame([_offer("a", 0)]), "s", "2026-01-01", path)
    assert db.stats(path)["prices"] == 0


def test_benchmarks_round_trip(path):
    db.save_benchmark("k", pd.DataFrame({"Name": ["x", "y"], "Note": [2, 1], "URL": [None, "u"]}), "2026-01-01", path)
    assert db.load_benchmark("k", path)["Name"].tolist() == ["x", "y"]
    assert db.load_benchmark("missing", path) is None


def test_price_drop_detection(path):
    days = ["2026-01-01", "2026-01-10", "2026-01-20", "2026-01-25"]
    a = [1000, 1000, 1100, 850]  # drops 23 % from its high, on the last day
    b = [600, 590, 600, 580]  # small moves only
    for day, pa, pb in zip(days, a, b):
        db.save_laptops(pd.DataFrame([_offer("a", pa, "A"), _offer("b", pb, "B")]), "s", day, path)
    current = db.load_current(path)
    drops = history.price_drops(current, db.load_prices(current["laptop_id"], path), min_drop=0.10)
    assert drops["Name"].tolist() == ["A"]
    row = drops.iloc[0]
    assert row["Recent_high"] == 1100 and row["Previous"] == 1100
    assert row["Drop"] == pytest.approx(1 - 850 / 1100)


def test_old_drop_is_not_reported(path):
    # "A" dropped a month ago; the latest scrape is on 2026-02-01.
    for day, price in [("2026-01-01", 1000), ("2026-01-02", 700), ("2026-02-01", 700)]:
        db.save_laptops(pd.DataFrame([_offer("a", price, "A")]), "s", day, path)
    current = db.load_current(path)
    assert history.price_drops(current, db.load_prices(current["laptop_id"], path), recent_days=7)["Name"].tolist() == []


def test_merge_sources_by_manufacturer_reference():
    df = pd.DataFrame([
        {**_offer("cm/1", 1100, "Asus TUF Gaming A15 TUF507RW-HN071W"), "Source": "comparez-malin", "Res": "Full HD 1920 x 1080", "laptop_id": 1},
        {**_offer("ldn/9", 999, 'Asus TUF Gaming A15 TUF507RW-HN071W 15.6" Ryzen 7', "LDLC"), "Source": "ledenicheur", "laptop_id": 9},
        {**_offer("ldn/10", 700, "Other laptop 82YU019CFR"), "Source": "ledenicheur", "laptop_id": 10},
    ])
    merged = pipeline.merge_sources(df).set_index("Name")
    assert len(merged) == 2
    row = merged.loc["Asus TUF Gaming A15 TUF507RW-HN071W"]  # specs from the fuller listing
    assert row["Price"] == 999 and row["PC_url"] == "ldn/9" and row["Seller"] == "LDLC"
    assert row["Offers"] == "comparez-malin, ledenicheur"
