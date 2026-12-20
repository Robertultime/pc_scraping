# pc_scraping

Find the laptops with the best specs for their price.

It scrapes every laptop listed on [comparez-malin.fr](https://www.comparez-malin.fr/informatique/pc-portable/),
matches each CPU and GPU to its [PassMark](https://www.cpubenchmark.net/) score, rates every laptop
and ranks them by **value**: how much better a laptop is than what its price usually buys.

## Setup

```bash
pip install -r requirements.txt
```

## Use

```bash
python -m pc_scraping scrape                 # today's laptops + all benchmarks (≈200 pages, a few minutes)
python -m pc_scraping scrape --max-pages 3   # quick test run
python -m pc_scraping scrape --bench-only    # only refresh PassMark scores

python -m pc_scraping best --max-price 1200  # best deals in the terminal
python -m pc_scraping coverage               # which CPUs/GPUs have no benchmark match
python -m pc_scraping app                    # dashboard (same as: streamlit run app.py)
```

Each scrape writes one CSV per day in `data/` (`pc_dataframe/`, `CPU_bench/`, `GPU_bench/`,
`CPU_single_bench/`, `CPU_eff_bench/`). Run it regularly to build a price history, which the dashboard shows.

## Dashboard

* **Best deals**: the laptops under your budget, sorted by value, with a link to the offer.
* **What matters to you**: one slider per criterion, so a gamer and an office user get different rankings.
* **Score vs price**: every laptop against the curve of what each price usually buys.
* **Price history**: price of the selected laptops over all snapshots.
* **Benchmark coverage**: CPUs/GPUs that could not be matched, to fix with an override.

## How the score works

| Criterion | Source | Scale |
|---|---|---|
| GPU | PassMark G3D Mark | log, between the 2nd and 98th percentile of listed laptops |
| CPU multi-thread | PassMark CPU Mark | same |
| CPU single-thread | PassMark single-thread | same |
| CPU efficiency | PassMark CPU Mark per watt | same |
| RAM, storage | listing | sigmoid, most reward for the first gigabytes |
| Resolution | listing | log of pixels, 1366×768 → 0, 3840×2400 → 1 |
| Screen quality | listing | panel type (OLED > IPS > VA > TN) and refresh rate (60 → 165 Hz) |

The final score is the weighted mean (default weights favour the GPU, as before). Missing benchmarks are
estimated (low for an unknown GPU, median otherwise) and lower the **Coverage** column, so you can
filter on laptops whose CPU and GPU were really found.

**Value** = score − the median score of laptops at the same price, refitted on every snapshot.

### Fixing a wrong or missing match

Names are matched automatically (see `pc_scraping/matching.py`). If `coverage` shows a name that is not
matched, or a match looks wrong, add it to `CPU_OVERRIDES` or `GPU_OVERRIDES` in that file:

```python
GPU_OVERRIDES = {"Apple M5 GPU": "Apple M5 10 Core"}
```

## Layout

```
pc_scraping/
  laptops.py     scrape and parse the comparez-malin listing
  benchmarks.py  scrape PassMark charts
  specs.py       parse RAM, storage, screen, resolution strings
  matching.py    match CPU/GPU names to PassMark names
  scoring.py     sub-scores, final score, value, best deals
  pipeline.py    scrape → save → load → score
  cli.py         command line
app.py           Streamlit dashboard
tests/           pytest suite, with real HTML from both sites as fixtures
data/            daily snapshots
notebooks/       exploration notebooks (not used by the package)
```

Run the tests with `python -m pytest`.
