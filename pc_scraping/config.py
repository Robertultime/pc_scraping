"""Central settings: URLs, data folders and request behaviour."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
LAPTOPS_DIR = DATA_DIR / "pc_dataframe"
CPU_BENCH_DIR = DATA_DIR / "CPU_bench"
GPU_BENCH_DIR = DATA_DIR / "GPU_bench"
CPU_SINGLE_DIR = DATA_DIR / "CPU_single_bench"
CPU_EFF_DIR = DATA_DIR / "CPU_eff_bench"

SITE_ROOT = "https://www.comparez-malin.fr"
LAPTOPS_URL = f"{SITE_ROOT}/informatique/pc-portable/"

# PassMark publishes its charts in three pages; together they cover laptop
# chips (including integrated GPUs) far better than the high-end page alone.
CPU_BENCH_URLS = [
    "https://www.cpubenchmark.net/high_end_cpus.html",
    "https://www.cpubenchmark.net/mid_range_cpus.html",
    "https://www.cpubenchmark.net/low_end_cpus.html",
]
GPU_BENCH_URLS = [
    "https://www.videocardbenchmark.net/high_end_gpus.html",
    "https://www.videocardbenchmark.net/mid_range_gpus.html",
    "https://www.videocardbenchmark.net/low_end_gpus.html",
]
# Extra CPU benchmarks: single-thread speed (snappiness in everyday use) and
# CPU Mark per watt of TDP (a proxy for battery life and heat).
CPU_SINGLE_URLS = ["https://www.cpubenchmark.net/singleThread.html"]
CPU_EFF_URLS = ["https://www.cpubenchmark.net/power_performance.html"]

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
)
REQUEST_TIMEOUT = 20  # seconds
MAX_RETRIES = 3
DEFAULT_WORKERS = 4  # parallel page downloads; keep it small to stay polite
