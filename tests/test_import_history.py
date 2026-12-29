import sqlite3
import tarfile

import pandas as pd
import pytest

from pc_scraping import db, storage


def _day(prices, name="Laptop"):
    """{url suffix: price} -> one scrape; padded so that every day counts as complete."""
    rows = [{"Name": name, "Price": p, "Seller": "Shop", "PC_url": f"https://shop.example/{u}"} for u, p in prices.items()]
    return pd.DataFrame(rows)


DAYS = {
    "2026-01-01": _day({"a": 1000, "b": 500}, "old name"),
    "2026-01-02": _day({"a": 900, "b": 500}),
    "2026-01-03": _day({"a": 900, "b": 450}),
    "2026-01-04": _day({"a": 1000, "b": 450}, "new name"),
}


def _dump(path):
    with sqlite3.connect(path) as conn:
        return (conn.execute("SELECT url, date, price, seller FROM prices JOIN laptops ON id = laptop_id ORDER BY url, date").fetchall(),
                conn.execute("SELECT url, name, first_seen, last_seen FROM laptops ORDER BY url").fetchall(),
                conn.execute("SELECT * FROM scrapes ORDER BY source, date").fetchall())


@pytest.fixture
def in_order(tmp_path):
    path = tmp_path / "in_order.sqlite"
    for date, df in DAYS.items():
        db.save_laptops(df, "s", date, path)
    return path


def test_older_days_added_later_give_the_same_database(in_order, tmp_path):
    path = tmp_path / "late.sqlite"
    db.save_laptops(DAYS["2026-01-01"], "s", "2026-01-01", path)
    db.save_laptops(DAYS["2026-01-04"], "s", "2026-01-04", path)  # "a" is back at 1000: no row is stored
    assert db.import_snapshots(DAYS.items(), "s", path) == {"days": 2, "skipped": 2}
    assert _dump(path) == _dump(in_order)
    assert set(db.load_current(path)["Name"]) == {"new name"}


def test_importing_twice_changes_nothing(in_order):
    before = _dump(in_order)
    assert db.import_snapshots(DAYS.items(), "s", in_order) == {"days": 0, "skipped": 4}
    assert _dump(in_order) == before


def test_partial_scrape_does_not_hide_the_other_laptops(tmp_path):
    path = tmp_path / "partial.sqlite"
    db.save_laptops(_day({c: 500 for c in "abcdef"}), "s", "2026-01-01", path)
    db.save_laptops(_day({"a": 400}), "s", "2026-01-02", path)
    current = db.load_current(path).set_index("PC_url")["Price"]
    assert len(current) == 6 and current["https://shop.example/a"] == 400
    assert db.scrape_dates(path) == {"s": ["2026-01-01"]}


@pytest.mark.parametrize("archive", [False, True])
def test_daily_files_are_read_from_a_folder_or_an_archive(tmp_path, archive):
    folder = tmp_path / "backup"
    (folder / "history").mkdir(parents=True)
    DAYS["2026-01-02"].to_csv(folder / "history" / "laptops_2026-01-02.csv.gz", index=False)
    pd.concat([DAYS["2026-01-01"], pd.DataFrame([{"Price": 1, "PC_url": None}])]).to_csv(folder / "laptops_2026-01-01.csv", index=False)
    (folder / "laptops_latest.csv").write_text("not dated")
    (folder / "cpu_bench_2026-01-01.csv").write_text("not laptops")
    source = folder
    if archive:
        source = tmp_path / "backup.tar.xz"
        with tarfile.open(source, "w:xz") as tar:
            tar.add(folder, "backup")
    days = list(storage.daily_snapshots(source))
    assert [d for d, _ in days] == ["2026-01-01", "2026-01-02"]
    assert [len(df) for _, df in days] == [2, 2]


def test_specs_of_the_aws_files_read_like_those_of_the_scraper(tmp_path):
    day = DAYS["2026-01-01"].head(1).assign(
        CPU="Intel Core Ultra 7 255H(16 coeurs x \n\t\t\t5.10 GHz)", GPU="Nvidia RTX 5060 (mobile)(6 Go)Version : 2497 MHz")
    path = tmp_path / "db.sqlite"
    db.import_snapshots([("2026-01-01", day)], "s", path)
    row = db.load_current(path).iloc[0]
    assert row["CPU"] == "Intel Core Ultra 7 255H (16 coeurs x 5.10 GHz)"
    assert row["GPU"] == "Nvidia RTX 5060 (mobile) (6 Go) Version : 2497 MHz"
