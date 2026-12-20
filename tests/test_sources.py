from pathlib import Path

from bs4 import BeautifulSoup

from pc_scraping import ledenicheur, notebookcheck

FIXTURES = Path(__file__).parent / "fixtures"


def _soup(name):
    return BeautifulSoup((FIXTURES / name).read_text(encoding="utf-8"), "html.parser")


def test_notebookcheck_gpu_table():
    df = notebookcheck.parse_benchmark_table(_soup("notebookcheck_gpu.html"))
    assert df["Name"].tolist() == ["NVIDIA GeForce RTX 5090 Laptop", "Intel Arc Graphics 140V"]
    assert df["3DMark Time Spy Graphics"].tolist() == [24521, 4106.5]
    assert df.loc[1, "Perf. Rating"] == 21.3  # "~21.3<sup>45%</sup>": the percentage is not part of the value
    assert df["3DMark Cloud Gate GPU"].isna().tolist() == [False, True]


def test_notebookcheck_cpu_table_and_bench_shape():
    df = notebookcheck.parse_benchmark_table(_soup("notebookcheck_cpu.html"))
    bench = notebookcheck._as_bench(df, "Cinebench R23 Multi Core")
    assert bench.columns.tolist() == ["Name", "Note", "URL"]
    assert bench["Name"].tolist() == ["Intel Core 7 230H"]  # chips without the benchmark are dropped


def test_js_string_decoding():
    assert ledenicheur.decode_js_string(r"Taille \xE9cran 16\\\" \u2019 it\'s") == "Taille écran 16\\\" ’ it's"


def test_ledenicheur_page():
    rows, total = ledenicheur.parse_page((FIXTURES / "ledenicheur_page.html").read_text(encoding="utf-8"))
    assert total == 2559
    assert len(rows) == 3  # the product without a price is skipped
    mac, asus, lenovo = rows
    assert mac["CPU"] == "Apple M5" and mac["RAM"] == "16 Go" and mac["Memory"] == "512 Go (SSD)"
    assert mac["Name"].startswith("Apple MacBook Air 13”")
    assert asus["CPU"] == "Core 7 240H"  # empty property, read from the name
    assert asus["Memory"] == "1 To (SSD)" and asus["Price"] == 1429.99 and asus["Seller"] == "Joybuy"
    assert asus["PC_url"] == "https://ledenicheur.fr/product.php?p=15796121"
    assert lenovo["GPU"] is None and lenovo["CPU"] == "Ryzen 5 7530U"
