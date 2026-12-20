from pc_scraping import laptops


def test_last_page_is_highest_linked_page(listing_soup):
    # The old code read the "Next" link (page 2) and crashed when there was only one.
    assert laptops.get_last_page(listing_soup) == 202


def test_page_url():
    assert laptops.page_url(1).endswith("/pc-portable/")
    assert laptops.page_url(5).endswith("/pc-portable/5/")


def test_parse_listing_skips_ads_and_reads_specs(listing_soup):
    rows = laptops.parse_listing(listing_soup)
    assert [r["Name"] for r in rows] == ["Lenovo V15 G4 AMN (82YU019CFR)", "Lenovo LOQ 15IRH11E (83Y900BNFR)"]
    loq = rows[1]
    assert loq["Price"] == 1379.99
    assert loq["Seller"] == "Fnac"
    assert loq["CPU"] == "Intel Core 7 230H (10 coeurs x 5.20 GHz)"
    assert loq["GPU"].startswith("Nvidia GeForce RTX 3050 (8 Go)")
    assert loq["RAM"] == "16 Go DDR4 - 3200 MHz"
    assert loq["Memory"] == "512 Go (SSD M.2 PCI-e 4.0)"
    assert loq["OS"] == "Windows 11 Famille"
    assert loq["Res"] == "Résolution Full HD 1920 x 1200 pixels (16/10)"
    assert loq["PC_url"] == "https://www.comparez-malin.fr/informatique/pc-portable/lenovo-loq-15irh11e-83y900bnfr.html"


def test_classify_specs_handles_any_order_and_missing_core_count():
    specs = laptops.classify_specs([
        'Écran tactile 14.0" OLED (anti-reflets) 120 Hz',
        "Résolution QHD 2880 x 1800 pixels (16/10)",
        "Windows 11 Pro",
        "Nvidia RTX Spark N1X - 6144 Core",
        "Nvidia Blackwell GPU Architecture",
        "64 Go LPDDR5X - 7467 MHz",
        "1 To (SSD M.2 PCI-e 4.0)",
        "Wi-Fi 7 • Bluetooth 5.4",
    ])
    assert specs["CPU"] == "Nvidia RTX Spark N1X - 6144 Core"
    assert specs["GPU"] == "Nvidia Blackwell GPU Architecture"
    assert specs["Memory"] == "1 To (SSD M.2 PCI-e 4.0)"


def test_classify_specs_ram_without_frequency_is_not_a_gpu():
    specs = laptops.classify_specs(["Apple M5 (10 coeurs x 4.40 GHz)", "Apple M5 GPU", "24 Go", "512 Go (SSD)"])
    assert specs["RAM"] == "24 Go"
    assert specs["GPU"] == "Apple M5 GPU"
