"""Discord alerts of the scraper. Run with: python -m pytest aws/tests"""
import datetime
import gzip
import importlib.util
import io
import json
import sys
import types
from pathlib import Path

import pandas as pd
import pytest

WEBHOOK = "https://discord.com/api/webhooks/1/secret-token"
TODAY = datetime.date.today()


class ClientError(Exception):
    pass


class NoSuchKey(ClientError):
    pass


class S3:
    exceptions = types.SimpleNamespace(ClientError=ClientError, NoSuchKey=NoSuchKey)

    def __init__(self):
        self.files = {}

    def get_object(self, Bucket, Key):
        if Key not in self.files:
            raise NoSuchKey(Key)
        return {"Body": io.BytesIO(self.files[Key])}

    def put_object(self, Bucket, Key, Body):
        self.files[Key] = Body


@pytest.fixture
def s3(monkeypatch):
    s3 = S3()
    monkeypatch.setitem(sys.modules, "boto3", types.SimpleNamespace(client=lambda _name: s3))
    return s3


@pytest.fixture
def scraper(s3, monkeypatch):
    path = Path(__file__).parent.parent / "scraper" / "lambda_function.py"
    spec = importlib.util.spec_from_file_location("scraper_alerts", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("ALERT_MIN_DISCOUNT", "ALERT_MIN_DROP", "ALERT_MIN_PRICE", "ALERT_MAX_PRICE", "ALERT_MIN_RAM", "ALERT_CPU_TOP"):
        monkeypatch.delenv(name, raising=False)
    # Lower than the real defaults, to test the rules with ordinary prices.
    monkeypatch.setenv("ALERT_MIN_DISCOUNT", "40")
    monkeypatch.setenv("ALERT_MIN_DROP", "30")
    monkeypatch.setenv("ALERT_MIN_PRICE", "0")
    monkeypatch.setenv("ALERT_MIN_RAM", "0")
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", WEBHOOK)
    monkeypatch.setattr(module.time, "sleep", lambda seconds: None)
    return module


@pytest.fixture
def discord(scraper, monkeypatch):
    """Stands in for Discord: keeps the messages, answers with the next status (200 by default)."""
    fake = types.SimpleNamespace(messages=[], statuses=[])

    def post(url, params, json, timeout):
        assert url == WEBHOOK
        status = fake.statuses.pop(0) if fake.statuses else 200
        if status == 200:
            fake.messages.append(json)
        return types.SimpleNamespace(ok=status == 200, status_code=status, headers={"Retry-After": "1"})

    monkeypatch.setattr(scraper.requests, "post", post)
    return fake


def laptops(prices, cpu="Intel Core Ultra 7 355"):
    return pd.DataFrame([{
        "Name": f"PC {name}", "PC_url": f"https://example.test/{name}", "Price": float(price), "Seller": "Shop",
        "CPU_clean": cpu, "GPU": "Nvidia RTX 5060 (mobile) (8 Go) Version : 2547 MHz", "RAM_Go": 16.0,
        "RAM": "16 Go DDR5", "Memory": "512 Go", "Screen": 'Écran 16"', "Img_url": "https://example.test/a.jpg",
    } for name, price in prices.items()])


USUAL = {"a": 1000, "b": 1000, "c": 1000, "d": 1000, "e": 1000}


def add_history(s3, prices, days=5):
    for n in range(1, days + 1):
        key = f"history/laptops_{TODAY - datetime.timedelta(days=n)}.csv.gz"
        s3.files[key] = gzip.compress(laptops(prices).to_csv(index=False).encode())


def titles(message):
    return [e["title"] for e in message["embeds"]]


def test_much_cheaper_than_similar_laptops(scraper, s3, discord):
    scraper.send_alerts(laptops({**USUAL, "good": 600, "ordinary": 800}))
    [message] = discord.messages
    assert titles(message) == ["PC good"]
    assert "600 €" in message["embeds"][0]["description"]
    assert "40% sous les portables similaires (1 000 €)" in message["embeds"][0]["description"]


def test_price_drop(scraper, s3, discord):
    add_history(s3, {**USUAL, "drop": 1000})
    scraper.send_alerts(laptops({**USUAL, "drop": 690}))
    assert titles(discord.messages[0]) == ["PC drop"]
    assert "31% sous son prix habituel" in discord.messages[0]["embeds"][0]["description"]


def test_a_drop_from_an_inflated_price_is_not_a_deal(scraper, s3, discord):
    add_history(s3, {**USUAL, "inflated": 2000})
    scraper.send_alerts(laptops({**USUAL, "inflated": 1200}))
    assert discord.messages == []


def test_too_few_days_or_similar_laptops(scraper, s3, discord):
    add_history(s3, {"x": 1000}, days=2)
    scraper.send_alerts(laptops({"x": 500, "y": 1000, "z": 1000}))
    assert discord.messages == []


def test_listing_errors_and_accessories_are_ignored(scraper, s3, discord):
    scraper.send_alerts(laptops({**USUAL, "error": 200, "sleeve": 20}))
    assert discord.messages == []


def test_only_the_best_cpus(scraper, s3, discord):
    slow = laptops({**{f"s{n}": 500 for n in range(14)}, "cheap": 250}, cpu="Intel N100")
    unknown = laptops({**{f"u{n}": 3000 for n in range(5)}, "new chip": 1500}, cpu="Intel Core Ultra 9 999")
    best = laptops({**USUAL, "good": 600}, cpu="Intel Core Ultra 9 285H")
    scraper.send_alerts(pd.concat([slow, unknown, best], ignore_index=True))
    assert titles(discord.messages[0]) == ["PC good"]
    assert "Score CPU : 34 256" in discord.messages[0]["embeds"][0]["description"]


def test_every_top_cpu_name_is_written_as_the_site_does(scraper):
    # The names are looked up after the "(16 coeurs x 5.30 GHz)" part has been removed.
    assert not any("(" in name for name in scraper.cpu_scores())


def test_default_bar_is_high(scraper, s3, discord, monkeypatch):
    monkeypatch.delenv("ALERT_MIN_DISCOUNT")
    monkeypatch.delenv("ALERT_MIN_DROP")
    # "drop" has similar laptops at 1 000 €, so only its own fall can qualify it.
    add_history(s3, {**USUAL, "drop": 1300, "small drop": 1050})
    scraper.send_alerts(laptops({**USUAL, "f": 1000, "g": 1000, "exceptional": 600, "good": 720,
                                 "drop": 800, "small drop": 760}))
    assert titles(discord.messages[0]) == ["PC exceptional", "PC drop"]


def test_settings(scraper, s3, discord, monkeypatch):
    monkeypatch.setenv("ALERT_MIN_DISCOUNT", "15")
    monkeypatch.setenv("ALERT_MAX_PRICE", "700")
    scraper.send_alerts(laptops({**USUAL, "good": 600, "over budget": 800}))
    assert titles(discord.messages[0]) == ["PC good"]


def test_default_price_range(scraper, s3, discord, monkeypatch):
    monkeypatch.delenv("ALERT_MIN_PRICE")
    usual = {f"n{i}": 3800 for i in range(12)}
    scraper.send_alerts(laptops({**usual, "too cheap": 1199, "low": 1199.99, "high": 2000, "too dear": 2001}))
    assert titles(discord.messages[0]) == ["PC low", "PC high"]


def test_minimum_ram(scraper, s3, discord, monkeypatch):
    monkeypatch.delenv("ALERT_MIN_RAM")
    small, big = laptops({**USUAL, "16 GB": 600}), laptops({**{f"b{n}": 1500 for n in range(5)}, "32 GB": 850})
    big["RAM_Go"] = 32.0
    scraper.send_alerts(pd.concat([small, big], ignore_index=True))
    assert titles(discord.messages[0]) == ["PC 32 GB"]


def test_announced_once_then_again_only_if_cheaper(scraper, s3, discord):
    for price, expected in [(600, 1), (600, 1), (580, 1), (569, 2), (569, 2)]:
        scraper.send_alerts(laptops({**USUAL, "good": price}))
        assert len(discord.messages) == expected, price


def test_forgotten_after_30_days(scraper, s3, discord):
    old = str(TODAY - datetime.timedelta(days=31))
    s3.files[scraper.STATE_KEY] = json.dumps({"https://example.test/gone": {"price": 1, "seen": old}}).encode()
    scraper.send_alerts(laptops(USUAL))
    assert json.loads(s3.files[scraper.STATE_KEY]) == {}


def test_many_deals_make_one_message(scraper, s3, discord):
    scraper.send_alerts(laptops({**{f"n{i}": 1000 for i in range(20)}, **{f"d{i}": 500 + i for i in range(8)}}))
    [message] = discord.messages
    assert titles(message) == [f"PC d{i}" for i in range(5)]
    assert "8 très bonnes affaires" in message["content"]
    scraper.send_alerts(laptops({**{f"n{i}": 1000 for i in range(20)}, **{f"d{i}": 500 + i for i in range(8)}}))
    assert len(discord.messages) == 1


def test_a_refused_message_is_tried_again_the_next_day(scraper, s3, discord):
    discord.statuses = [404]
    with pytest.raises(RuntimeError, match="404"):
        scraper.send_alerts(laptops({**USUAL, "good": 600}))
    assert scraper.STATE_KEY not in s3.files
    scraper.send_alerts(laptops({**USUAL, "good": 600}))
    assert len(discord.messages) == 1


def test_waits_when_discord_is_busy(scraper, s3, discord):
    discord.statuses = [429, 503]
    scraper.send_alerts(laptops({**USUAL, "good": 600}))
    assert len(discord.messages) == 1


def test_the_webhook_address_never_reaches_the_error(scraper, monkeypatch):
    def post(url, **kwargs):
        raise scraper.requests.ConnectionError(f"cannot reach {url}")

    monkeypatch.setattr(scraper.requests, "post", post)
    with pytest.raises(RuntimeError) as error:
        scraper.post_to_discord("x")
    assert "secret-token" not in str(error.value)
    assert error.value.__suppress_context__


def run_handler(scraper, monkeypatch, df):
    monkeypatch.setattr(scraper.LaptopScraper, "run", lambda self: df)
    monkeypatch.setattr(scraper.DataProcessor, "process_laptops", staticmethod(lambda df: df))
    monkeypatch.setattr(scraper.BenchmarkScraper, "get_benchmark", lambda self, type_: pd.DataFrame())
    monkeypatch.setattr(scraper, "save_and_upload", lambda *args: None)
    return scraper.lambda_handler({}, None)


def test_the_run_survives_a_discord_failure(scraper, s3, discord, monkeypatch):
    discord.statuses = [404]
    assert run_handler(scraper, monkeypatch, laptops({**USUAL, "good": 600}))["statusCode"] == 200


def test_off_without_a_webhook(scraper, s3, discord, monkeypatch):
    monkeypatch.delenv("DISCORD_WEBHOOK_URL")
    assert run_handler(scraper, monkeypatch, laptops({**USUAL, "good": 600}))["statusCode"] == 200
    assert discord.messages == [] and s3.files == {}


def test_connection_test_does_not_scrape(scraper, discord, monkeypatch):
    monkeypatch.setattr(scraper.LaptopScraper, "run", lambda self: pytest.fail("scraped"))
    scraper.lambda_handler({"test_alert": True}, None)
    assert "branchées" in discord.messages[0]["content"]
