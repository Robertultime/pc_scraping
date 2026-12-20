import math

from pc_scraping import specs


def test_resolution_old_and_new_formats():
    assert specs.parse_resolution("Résolution Full HD 1920 x 1080 pixels\n(16/9)") == {"Res_qual": "Full HD", "Res_w": 1920, "Res_h": 1080}
    assert specs.parse_resolution("Résolution QHD 2880 x 1800 pixels (16/10)")["Res_w"] == 2880
    assert math.isnan(specs.parse_resolution(None)["Res_w"])


def test_ram():
    assert specs.parse_ram("16 Go LPDDR5X - 8448 MHz") == {"RAM_Go": 16, "RAM_tech": "LPDDR5X", "RAM_frq": 8448}
    assert specs.parse_ram("24 Go")["RAM_Go"] == 24


def test_storage_sums_drives_and_converts_to():
    assert specs.parse_storage("1 To (SSD) + 512 Go (HDD)") == {"Mem_Go": 1512.0, "Mem_tech": "SSD"}
    assert specs.parse_storage("512 Go (SSD M.2 PCI-e 4.0)")["Mem_tech"] == "SSD M.2 PCI-e 4.0"


def test_screen():
    s = specs.parse_screen('Écran tactile 14.0" OLED (anti-reflets) 120 Hz')
    assert s == {"Screen_in": 14.0, "Screen_Hz": 120, "Panel": "OLED", "Touch": True}
    assert specs.parse_screen('Écran 15.6" LCD - TN (anti-reflets) 60 Hz')["Panel"] == "TN"
