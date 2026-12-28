import pandas as pd
import pytest

from pc_scraping import matching

# Real PassMark names (December 2026), including the look-alikes that make matching hard.
GPU_BENCH = [
    "GeForce RTX 5060", "GeForce RTX 5060 Laptop GPU", "GeForce RTX 5060 Ti 8GB",
    "GeForce RTX 5070 Laptop GPU", "GeForce RTX 5070 Ti Laptop GPU", "GeForce RTX 5070 Ti",
    "GeForce RTX 3050 Laptop GPU", "GeForce RTX 3050 6GB Laptop GPU", "GeForce RTX 3050 Ti Laptop GPU", "GeForce RTX 3050 OEM",
    "GeForce RTX 4050 Laptop GPU", "Radeon 610M", "Radeon 610M Ryzen 7 7840HX", "Radeon 840M",
    "Qualcomm Adreno X1-45 GPU", "Qualcomm Adreno X2-85 GPU", "Intel Arc 140V GPU", "Intel Arc 140V GPU RI",
    "Intel Arc B390 GPU", "Intel Graphics", "Intel UHD Graphics", "Intel UHD Graphics 620", "Intel Iris Xe",
    "RTX PRO 500 Blackwell Generation Laptop GPU", "RTX PRO 500 Blackwell Embedded GPU",
    "RTX 500 Ada Generation Laptop GPU", "Radeon 8060S", "Radeon RX Vega 8", "Radeon Vega 8",
    # Notebookcheck spellings
    "Apple M5 10-Core GPU", "Apple M5 8-Core GPU", "Apple M5 Pro 20-Core GPU", "Qualcomm SD X Adreno X1-85 3.8 TFLOPS",
]
CPU_BENCH = [
    "Intel Core Ultra 7 155H", "Intel Core Ultra 7 155U", "Intel Core i5-1335U", "Intel Core i5-13420H",
    "AMD Ryzen 7 5825U", "AMD Ryzen 5 PRO 7530U", "AMD Ryzen 5 7530U", "Intel Core 7 230H",
    "Intel Celeron N4500 @ 1.10GHz", "AMD Ryzen AI 9 HX 370", "AMD Ryzen AI 9 365", "Apple M3 Pro 12 Core",
    "Apple M5 Pro 18 Core", "Apple M5 Max 18 Core", "Apple M5 10 Core", "ARM Apple M5 Ultra 36 Core 0 MHz",
    "Snapdragon X2 Elite - X2E84100 - Qualcomm Oryo", "Snapdragon X2 Elite - X2E80100 - Qualcomm Oryo",
    "Intel Core i5-7200U @ 2.50GHz", "Intel Core i3-1315U", "Intel Core i3-1315UE",
]


@pytest.mark.parametrize("raw, expected", [
    ("Nvidia RTX 5060 (mobile) (8 Go)", "GeForce RTX 5060 Laptop GPU"),
    ("Nvidia GeForce RTX 5070 Ti (mobile) (12 Go)", "GeForce RTX 5070 Ti Laptop GPU"),
    ("Nvidia GeForce RTX 5070 (mobile) (8 Go)", "GeForce RTX 5070 Laptop GPU"),
    ("Nvidia GeForce RTX 3050 (6 Go) Version : 1492 MHz / 75 W", "GeForce RTX 3050 Laptop GPU"),
    ("Nvidia GeForce RTX 3050 Ti Max-Q(4 Go)", "GeForce RTX 3050 Ti Laptop GPU"),
    ("Nvidia GeForce RTX 4050 (Mobile) (6 Go)", "GeForce RTX 4050 Laptop GPU"),
    ("AMD Radeon 610M", "Radeon 610M"),
    ("Qualcomm Adreno X1-45", "Qualcomm Adreno X1-45 GPU"),
    ("Qualcomm X2-85", "Qualcomm Adreno X2-85 GPU"),
    ("Intel Arc Graphics 140V", "Intel Arc 140V GPU"),
    ("Intel Arc B390", "Intel Arc B390 GPU"),
    ("Intel Intel Graphics", "Intel Graphics"),
    ("Intel UHD Graphics (64 EU) - Raptor Lake", "Intel UHD Graphics"),
    ("Intel Iris Xe Graphics (96 EU) - Raptor Lake", "Intel Iris Xe"),
    ("Nvidia RTX PRO 500-Blackwell (6 Go)", "RTX PRO 500 Blackwell Generation Laptop GPU"),
    ("Nvidia RTX 500 ADA (4 Go)", "RTX 500 Ada Generation Laptop GPU"),
    ("AMD Radeon RX 8060S", "Radeon 8060S"),
    ("AMD Radeon RX Vega 8", "Radeon RX Vega 8"),
    ("Apple M5 (10/10c)", "Apple M5 10-Core GPU"),
    ("Apple M5 Pro", "Apple M5 Pro 20-Core GPU"),
    ("Adreno X1-85", "Qualcomm SD X Adreno X1-85 3.8 TFLOPS"),
    ("ARM Mali-G57 MC2", None),
    ("Apple A18 Pro", None),
])
def test_gpu_matching(raw, expected):
    assert matching.match_gpus(pd.Series([raw]), GPU_BENCH).iloc[0] == expected


@pytest.mark.parametrize("raw, expected", [
    ("Intel Core Ultra 7 155H (16 coeurs x 4.80 GHz)", "Intel Core Ultra 7 155H"),
    ("Intel Core i5-1335U(10 coeurs 4.60 GHz)", "Intel Core i5-1335U"),
    ("AMD Ryzen 5 7530U (6 coeurs x 4.50 GHz)", "AMD Ryzen 5 7530U"),
    ("AMD Ryzen 5 Pro 7530U (6 coeurs x 4.50 GHz)", "AMD Ryzen 5 PRO 7530U"),
    ("Intel Core 7 230H (10 coeurs x 5.20 GHz)", "Intel Core 7 230H"),
    ("Intel Celeron N4500 (2 coeurs x 2.80 GHz)", "Intel Celeron N4500 @ 1.10GHz"),
    ("AMD Ryzen AI 9 HX 370 (12 coeurs x 5.10 GHz)", "AMD Ryzen AI 9 HX 370"),
    ("Apple Silicon M3 Pro (12 / 18c)", "Apple M3 Pro 12 Core"),
    ("Qualcomm Snapdragon X (8 coeurs x 2.98 GHz)", None),
    ("Apple M5 (10 coeurs)", "Apple M5 10 Core"),
    ("Apple M5Pro", "Apple M5 Pro 18 Core"),
    ("Snapdragon X2 Elite X2E-84-100", "Snapdragon X2 Elite - X2E84100 - Qualcomm Oryo"),
    ("i5 7200U", "Intel Core i5-7200U @ 2.50GHz"),
    ("Qualcomm Snapdragon X2 Elite X2-80-100", "Snapdragon X2 Elite - X2E80100 - Qualcomm Oryo"),
    ("i3 1315U", "Intel Core i3-1315U"),
])
def test_cpu_matching(raw, expected):
    assert matching.match_cpus(pd.Series([raw]), CPU_BENCH).iloc[0] == expected


def test_overrides_win(monkeypatch):
    monkeypatch.setitem(matching.GPU_OVERRIDES, "Apple A18 Pro", "Intel Graphics")
    assert matching.match_gpus(pd.Series(["Apple A18 Pro"]), GPU_BENCH).iloc[0] == "Intel Graphics"
