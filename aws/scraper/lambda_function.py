import requests
from bs4 import BeautifulSoup
import pandas as pd
import numpy as np
import datetime
import os
import re
import tempfile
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

# --- MAIN LAMBDA HANDLER ---

def lambda_handler(event, context):

    root = logging.getLogger()
    if root.handlers:
        for handler in root.handlers:
            handler.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))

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

    logger.info("Job Complete.")
    return {
        'statusCode': 200,
        'body': 'Scraping finished successfully.'
    }
