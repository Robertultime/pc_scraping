import requests
from bs4 import BeautifulSoup
import pandas as pd
import numpy as np
import datetime
import io
import json
import os
import re
import tempfile
import time
import logging
import boto3
from concurrent.futures import ThreadPoolExecutor, as_completed
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# --- CONFIGURATION ---
# PASTE YOUR BUCKET NAME HERE (e.g., "my-laptop-prices-fr-2025")
BUCKET_NAME = "pc-scraped"
# ---------------------

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

BASE_URL = "https://www.comparez-malin.fr"
PC_LIST_URL = f"{BASE_URL}/informatique/pc-portable"

# The site has about 200 pages of 10 laptops. Far fewer means that the scrape is broken:
# fail (visible in AWS) instead of saving a nearly empty file.
MIN_PAGES = 50
MAX_FAILED_SHARE = 0.2

class ScraperUtils:
    def __init__(self):
        self.session = requests.Session()
        retries = Retry(total=3, backoff_factor=1, status_forcelist=[500, 502, 503, 504])
        self.session.mount('https://', HTTPAdapter(max_retries=retries))
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
            'Accept-Language': 'fr-FR,fr;q=0.9,en-US;q=0.8,en;q=0.7'
        })

    def get_soup(self, url):
        try:
            response = self.session.get(url, timeout=15)
            response.raise_for_status()
            return BeautifulSoup(response.text, 'html.parser')
        except requests.RequestException as e:
            logger.error(f"Error fetching {url}: {e}")
            return None

    def get_json(self, url, referer):
        try:
            headers = self.session.headers.copy()
            headers.update({
                "Accept": "application/json, text/javascript, */*; q=0.01",
                "X-Requested-With": "XMLHttpRequest",
                "Referer": referer
            })
            response = self.session.get(url, headers=headers, timeout=15)
            response.raise_for_status()
            return response.json()
        except requests.RequestException as e:
            logger.error(f"Error fetching JSON from {url}: {e}")
            return None

class LaptopScraper:
    def __init__(self, utils):
        self.utils = utils

    def get_total_pages(self):
        """Highest page number among the pagination links."""
        soup = self.utils.get_soup(f"{PC_LIST_URL}/")
        if not soup:
            raise RuntimeError("Could not load the first listing page")
        rels = [link["rel"][0] for link in soup.select("a.nojs[rel]") if link["rel"]]
        n_pages = max((int(rel) for rel in rels if rel.isdigit()), default=1)
        if n_pages < MIN_PAGES:
            raise RuntimeError(f"Only {n_pages} pages found: the site's pagination has probably changed")
        return n_pages

    def parse_laptop_div(self, div):
        try:
            price_tag = div.find('a', class_="btn btn-md btn-squared btn-success price go")
            if not price_tag:
                return None

            title_tag = div.find('a', class_='white')
            img_tag = div.find('img')

            name = title_tag.text.strip() if title_tag else "Unknown"
            pc_url = BASE_URL + title_tag['href'] if title_tag else ""

            raw_price = price_tag.text.replace(' ', '').replace('\xa0', '').replace('€', '').replace(',', '.')
            price = float(raw_price)

            img_url = img_tag['src'] if img_tag else ""
            images = div.find_all('img')
            seller = images[1]['alt'] if len(images) > 1 else "Unknown"

            components = div.find('ul').find_all('li')
            specs = [c.text.strip().replace('\xa0', '').replace('x\n', '') for c in components]

            if len(specs) < 8:
                return None

            return {
                "Name": name,
                "Screen": specs[0] if len(specs) > 0 else None,
                "Res": specs[1] if len(specs) > 1 else None,
                "OS": specs[2] if len(specs) > 2 else None,
                "CPU": specs[3] if len(specs) > 3 else None,
                "GPU": specs[4] if len(specs) > 4 else None,
                "RAM": specs[5] if len(specs) > 5 else None,
                "Memory": specs[6] if len(specs) > 6 else None,
                "Wifi": specs[7] if len(specs) > 7 else None,
                "Price": price,
                "Seller": seller,
                "PC_url": pc_url,
                "Img_url": img_url,
            }
        except Exception:
            return None

    def scrape_page(self, page_num):
        """Laptops of one page, or None if the page could not be loaded."""
        # "/?page=N" still answers, but with another list (more pages, fewer laptops for sale).
        url = f"{PC_LIST_URL}/{page_num}/" if page_num > 1 else f"{PC_LIST_URL}/"
        soup = self.utils.get_soup(url)
        if not soup:
            return None
        results = []
        divs = soup.find_all('div', class_=re.compile(r'col-.*m-b-10'))
        for div in divs:
            data = self.parse_laptop_div(div)
            if data:
                results.append(data)
        return results

    def run(self):
        n_pages = self.get_total_pages()
        logger.info(f"Found {n_pages} pages to scrape.")

        all_laptops = []
        failed = 0

        with ThreadPoolExecutor(max_workers=10) as executor:
            future_to_page = {executor.submit(self.scrape_page, i): i for i in range(1, n_pages + 1)}

            for i, future in enumerate(as_completed(future_to_page)):
                if i % 10 == 0:
                    logger.info(f"Progress: {i}/{n_pages} pages processed.")
                laptops = future.result()
                if laptops is None:
                    failed += 1
                else:
                    all_laptops.extend(laptops)

        if failed > n_pages * MAX_FAILED_SHARE:
            raise RuntimeError(f"{failed} of {n_pages} pages could not be loaded")
        if not all_laptops:
            raise RuntimeError("No laptop found on any page")

        # An offer can show up twice when the list moves during the scrape.
        df = pd.DataFrame(all_laptops).drop_duplicates(subset=["PC_url", "Price"]).reset_index(drop=True)
        logger.info(f"Scraped {len(df)} laptops, {failed} pages failed.")
        return df

class BenchmarkScraper:
    def __init__(self, utils=None):
        self.utils = utils
        self.BASE_HEADERS = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:145.0) Gecko/20100101 Firefox/145.0",
            "Accept": "application/json, text/javascript, */*; q=0.01",
            "Accept-Language": "en-US,en;q=0.5",
            "Accept-Encoding": "gzip, deflate, br, zstd",
            "X-Requested-With": "XMLHttpRequest",
            "Sec-Fetch-Dest": "empty",
            "Sec-Fetch-Mode": "cors",
            "Sec-Fetch-Site": "same-origin"
        }

    def _fetch_raw_data(self, page_url, data_url):
        try:
            session = requests.Session()
            session.get(page_url, headers={"User-Agent": "Mozilla/5.0"})

            response = session.get(
                data_url,
                headers={**self.BASE_HEADERS, "Referer": page_url}
            )
            response.raise_for_status()

            return pd.DataFrame(response.json().get("data", []))
        except Exception as e:
            logger.error(f"Error fetching benchmark data: {e}")
            return pd.DataFrame()

    def get_benchmark(self, type_):
        if type_ == 'cpu':
            page_url = "https://www.cpubenchmark.net/CPU_mega_page.html"
            data_url = "https://www.cpubenchmark.net/data/"
            col_name = "cpumark"
        elif type_ == 'gpu':
            page_url = "https://www.videocardbenchmark.net/GPU_mega_page.html"
            data_url = "https://www.videocardbenchmark.net/data/"
            col_name = "g3d"
        else:
            raise ValueError("Invalid benchmark type. Use 'cpu' or 'gpu'.")

        df = self._fetch_raw_data(page_url, data_url)

        if df.empty:
            return df

        if col_name in df.columns:
            df[col_name] = (
                df[col_name]
                .astype(str)
                .str.replace(",", "", regex=False)
            )
            df[col_name] = pd.to_numeric(df[col_name], errors='coerce').fillna(0).astype(int)
            return df[["name", col_name]]
        else:
            logger.error(f"Column '{col_name}' not found in response.")
            return pd.DataFrame()

class DataProcessor:
    @staticmethod
    def clean_storage(mem_str):
        if pd.isna(mem_str): return 0
        total_gb = 0
        matches = re.findall(r'(\d+)\s*(Go|To|TB|GB)', mem_str, re.IGNORECASE)
        for size, unit in matches:
            size = int(size)
            if unit.lower() in ['to', 'tb']:
                size *= 1000
            total_gb += size
        return total_gb

    @staticmethod
    def process_laptops(df):
        logger.info("Processing and cleaning laptop data...")

        df[['Res_w', 'Res_h']] = df['Res'].str.extract(r'(\d+)x(\d+)').astype(float)
        df['RAM_Go'] = df['RAM'].str.extract(r'(\d+)\s*Go').astype(float)
        df['Storage_Total_GB'] = df['Memory'].apply(DataProcessor.clean_storage)
        df['GPU_brand'] = df['GPU'].str.split().str[0]
        df['CPU_clean'] = df['CPU'].str.replace(r'\s*\(.*\)', '', regex=True).str.strip()

        return df

# --- AWS HELPER FUNCTIONS ---

# To keep the bucket small, only the newest full table is stored as plain CSV, under a name
# that is overwritten every day. scraping_analysis reads the last name in alphabetical order,
# and "latest" sorts after every date. The daily history is compressed (about 9 times smaller)
# and in its own folder, so that scraping_analysis never lists it.

def upload_to_s3(local_path, filename, folder):
    """Uploads a file to S3. An error stops the run, so that it shows in AWS."""
    s3 = boto3.client('s3')
    key = f"{folder}/{filename}"
    s3.upload_file(local_path, BUCKET_NAME, key)
    logger.info(f"Successfully uploaded to S3: {BUCKET_NAME}/{key}")

def save_and_upload(df, filename, subfolder):
    """Saves to /tmp (Lambda's only writable folder) and uploads to S3. A name in .gz is compressed."""
    tmp_path = os.path.join(tempfile.gettempdir(), filename)
    df.to_csv(tmp_path, index=False)
    upload_to_s3(tmp_path, filename, subfolder)

# --- DISCORD ALERTS ---

# Only laptops from ALERT_MIN_PRICE to ALERT_MAX_PRICE euros, with at least ALERT_MIN_RAM GB and one of
# the best CPUs count: the ALERT_CPU_TOP % best scores among the laptops listed today. Such a laptop is a "really good deal" when its price is either
#  - at least ALERT_MIN_DISCOUNT % below the median of the laptops listed today with the same
#    CPU, GPU and RAM, or
#  - at least ALERT_MIN_DROP % below its own median price of the last 30 days, without being
#    dearer than those similar laptops.
# The default values are meant to give about one alert a month.
# These are environment variables of the function, so they can be changed without touching the code.
# The scores (PassMark CPU Mark) come from cpu_scores.csv, next to this file. A CPU missing from it
# is never announced; the log names it.
CPU_SCORES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cpu_scores.csv")
STATE_KEY = "alerts/sent.json"
HISTORY_DAYS = 30
MIN_HISTORY_DAYS = 3      # days of known prices needed before speaking of a drop
MIN_PEERS = 5             # similar laptops needed before comparing with them
MIN_PRICE = 50            # below: an accessory, not a laptop
ERROR_RATIO = 0.3         # below 30 % of the usual price: most likely a listing error
MAX_ALERTS = 5            # laptops detailed in one message (Discord accepts 10)
REPEAT_DROP = 0.05        # a laptop already announced comes back only if 5 % cheaper


def env_number(name, default):
    return float(os.environ.get(name) or default)


def cpu_scores():
    """CPU Mark by CPU name, as written on the site (in lower case)."""
    table = pd.read_csv(CPU_SCORES)
    return dict(zip(table["cpu"].str.lower(), table["cpumark"]))


def past_prices(s3, today):
    """Prices of the previous days, from the compressed history (one row per laptop and day)."""
    days = []
    for n in range(1, HISTORY_DAYS + 1):
        key = f"history/laptops_{today - datetime.timedelta(days=n)}.csv.gz"
        try:
            body = s3.get_object(Bucket=BUCKET_NAME, Key=key)["Body"].read()
        except s3.exceptions.ClientError:
            continue  # no file for that day
        day = pd.read_csv(io.BytesIO(body), compression="gzip", usecols=["PC_url", "Price"])
        days.append(day.groupby("PC_url", as_index=False)["Price"].min())
    return pd.concat(days) if days else pd.DataFrame({"PC_url": [], "Price": []})


def find_deals(df, past):
    """The really good deals of the day, best first."""
    df = df[(df["Price"] >= MIN_PRICE) & df["PC_url"].fillna("").ne("")]
    df = df.sort_values("Price").drop_duplicates("PC_url").copy()

    cpu = df["CPU_clean"].str.lower()
    df["CPU_score"] = cpu.map(cpu_scores()).astype(float)
    unknown = sorted(df.loc[df["CPU_score"].isna(), "CPU_clean"].dropna().unique())
    if unknown:
        logger.warning(f"{len(unknown)} CPUs without a score, never announced: {', '.join(unknown)}")
    top_cpu = df["CPU_score"] >= df["CPU_score"].quantile(1 - env_number("ALERT_CPU_TOP", 25) / 100)

    gpu = df["GPU"].str.replace(r"\s*Version.*|\s+-\s.*", "", regex=True).str.lower().str.strip()
    peers = df.groupby([cpu, gpu, df["RAM_Go"]])["Price"]
    enough = peers.transform("size") >= MIN_PEERS
    df["Peer_price"] = peers.transform("median").where(enough)

    own = past.groupby("PC_url")["Price"].agg(["median", "size"])
    own = own.loc[own["size"] >= MIN_HISTORY_DAYS, "median"]
    df["Usual_price"] = df["PC_url"].map(own).astype(float)

    df["Discount"] = 1 - df["Price"] / df["Peer_price"]
    df["Drop"] = 1 - df["Price"] / df["Usual_price"]
    cheap = df["Discount"] >= env_number("ALERT_MIN_DISCOUNT", 30) / 100
    dropped = (df["Drop"] >= env_number("ALERT_MIN_DROP", 30) / 100) & ~(df["Discount"] < 0)
    error = df[["Discount", "Drop"]].max(axis=1) > 1 - ERROR_RATIO
    # Rounded, because 1 199,99 € is meant to count as 1 200 €.
    wanted = df["Price"].round().between(env_number("ALERT_MIN_PRICE", 1200), env_number("ALERT_MAX_PRICE", 2000))
    wanted &= df["RAM_Go"] >= env_number("ALERT_MIN_RAM", 32)

    deals = df[top_cpu & (cheap | dropped) & ~error & wanted].copy()
    deals["Best"] = deals[["Discount", "Drop"]].max(axis=1)
    return deals.sort_values("Best", ascending=False)


def euros(price):
    return f"{price:,.0f} €".replace(",", " ")


def deal_embed(deal):
    lines = [f"**{euros(deal['Price'])}** chez {deal['Seller']}"]
    if deal["Discount"] > 0:
        lines.append(f"{deal['Discount']:.0%} sous les portables similaires ({euros(deal['Peer_price'])})")
    if deal["Drop"] > 0:
        lines.append(f"{deal['Drop']:.0%} sous son prix habituel ({euros(deal['Usual_price'])})")
    lines.append(f"Score CPU : {deal['CPU_score']:,.0f} (PassMark)".replace(",", " "))
    lines.append(" · ".join(str(deal[c]) for c in ("CPU_clean", "GPU", "RAM", "Memory", "Screen") if pd.notna(deal[c])))
    embed = {"title": str(deal["Name"])[:256], "url": deal["PC_url"], "description": "\n".join(lines)[:2000]}
    if str(deal["Img_url"]).startswith("https://"):
        embed["thumbnail"] = {"url": deal["Img_url"]}
    return embed


def post_to_discord(content, embeds=()):
    """Sends one message. The webhook address is a secret: it must never reach the logs."""
    message = {"content": content, "embeds": list(embeds), "allowed_mentions": {"parse": []}}
    for attempt in range(3):
        try:
            response = requests.post(os.environ["DISCORD_WEBHOOK_URL"].strip(), params={"wait": "true"},
                                     json=message, timeout=10)
        except requests.RequestException as e:
            raise RuntimeError(f"Discord could not be reached ({type(e).__name__})") from None
        if response.ok:
            return
        if response.status_code != 429 and response.status_code < 500:
            break
        if attempt < 2:
            try:
                wait = float(response.headers.get("Retry-After", 2))
            except ValueError:
                wait = 2
            time.sleep(min(wait, 10))
    raise RuntimeError(f"Discord refused the message (HTTP {response.status_code})")


def send_alerts(df):
    """Announces the deals that were not announced yet, in a single message."""
    s3 = boto3.client("s3")
    today = datetime.date.today()
    try:
        sent = json.loads(s3.get_object(Bucket=BUCKET_NAME, Key=STATE_KEY)["Body"].read())
    except s3.exceptions.NoSuchKey:
        sent = {}  # first run

    deals = find_deals(df, past_prices(s3, today))
    is_new = [url not in sent or price <= sent[url]["price"] * (1 - REPEAT_DROP)
              for url, price in zip(deals["PC_url"], deals["Price"])]
    new = deals[is_new]
    logger.info(f"{len(deals)} really good deals, {len(new)} of them new.")

    if len(new):
        content = "🔥 **1 très bonne affaire**" if len(new) == 1 else f"🔥 **{len(new)} très bonnes affaires**"
        if len(new) > MAX_ALERTS:
            content += f", dont voici les {MAX_ALERTS} meilleures"
        post_to_discord(content, [deal_embed(deal) for _, deal in new.head(MAX_ALERTS).iterrows()])

    # Saved only after Discord accepted the message: otherwise it is tried again the next day.
    # A laptop is forgotten 30 days after it was last a deal.
    limit = str(today - datetime.timedelta(days=HISTORY_DAYS))
    sent = {url: deal for url, deal in sent.items() if deal["seen"] >= limit}
    for url, price in zip(deals["PC_url"], deals["Price"]):
        known = sent.get(url, {}).get("price", price)
        # Keep the announced price, so that a slow fall is announced once it adds up to 5 %.
        price = price if price <= known * (1 - REPEAT_DROP) else known
        sent[url] = {"price": price, "seen": str(today)}
    s3.put_object(Bucket=BUCKET_NAME, Key=STATE_KEY, Body=json.dumps(sent).encode())

# --- MAIN LAMBDA HANDLER ---

def lambda_handler(event, context):

    root = logging.getLogger()
    if root.handlers:
        for handler in root.handlers:
            handler.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))

    # Test event {"test_alert": true}: checks the Discord connection without scraping.
    if (event or {}).get("test_alert"):
        cpu_scores()  # fails here if the file was not deployed
        post_to_discord("✅ Les alertes bons plans sont bien branchées.")
        return {'statusCode': 200, 'body': 'Test message sent to Discord.'}

    logger.info("Starting Lambda execution...")

    utils = ScraperUtils()

    # 1. Scrape Laptops
    laptop_scraper = LaptopScraper(utils)
    df_laptops = laptop_scraper.run()

    df_laptops = DataProcessor.process_laptops(df_laptops)
    save_and_upload(df_laptops, "laptops_latest.csv", "laptops")
    save_and_upload(df_laptops, f"laptops_{datetime.date.today()}.csv.gz", "history")

    # 2. Scrape Benchmarks
    bench_scraper = BenchmarkScraper(utils)

    for type_ in ('cpu', 'gpu'):
        df_bench = bench_scraper.get_benchmark(type_)
        if df_bench.empty:
            logger.warning(f"No {type_} benchmark received, the last saved one stays in use.")
        else:
            save_and_upload(df_bench, f"{type_}_bench_latest.csv", "benchmarks")

    # 3. Discord alerts. Everything is saved by now, so a problem here does not fail the run.
    if os.environ.get("DISCORD_WEBHOOK_URL"):
        try:
            send_alerts(df_laptops)
        except Exception as e:
            logger.error(f"Discord alerts failed: {type(e).__name__}: {e}")
    else:
        logger.info("No DISCORD_WEBHOOK_URL, alerts are off.")

    logger.info("Job Complete.")
    return {
        'statusCode': 200,
        'body': 'Scraping finished successfully.'
    }
