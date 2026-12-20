from pathlib import Path

import pytest
from bs4 import BeautifulSoup

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def listing_soup():
    return BeautifulSoup((FIXTURES / "comparez_malin_page.html").read_text(encoding="utf-8"), "html.parser")


@pytest.fixture
def chart_soup():
    return BeautifulSoup((FIXTURES / "passmark_chartlist.html").read_text(encoding="utf-8"), "html.parser")
