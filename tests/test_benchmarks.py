from pc_scraping import benchmarks


def test_parse_chartlist_reads_scores_not_value_list(chart_soup):
    df = benchmarks.parse_chartlist(chart_soup, "https://www.cpubenchmark.net/laptop.html")
    assert df["Name"].tolist() == ["AMD Ryzen 9 9955HX3D", "Intel Xeon E5-2650 v4 @ 2.20GHz"]
    assert df["Note"].tolist() == [62148, 13177]
    assert df["Price ($)"].isna().tolist() == [True, False]
    assert df["URL"].iloc[0] == "https://www.cpubenchmark.net/cpu.php?cpu=AMD+Ryzen+9+9955HX3D&id=6641"
