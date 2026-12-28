# pc_scraping

Find the laptops with the best specs for their price.

It scrapes every laptop listed on [comparez-malin.fr](https://www.comparez-malin.fr/informatique/pc-portable/)
and [ledenicheur.fr](https://ledenicheur.fr/c/ordinateur-portable), matches each CPU and GPU to its
[PassMark](https://www.cpubenchmark.net/) and [Notebookcheck](https://www.notebookcheck.net/Mobile-Graphics-Cards-Benchmark-List.844.0.html)
scores, rates every laptop and ranks them by **value**: how much better a laptop is than what its price usually buys.
It keeps a price history and flags **sudden price drops**.

## Setup

```bash
pip install -r requirements.txt
```

## Use

```bash
python -m pc_scraping scrape                        # both sites + all benchmarks (a few minutes)
python -m pc_scraping scrape --source ledenicheur   # one site only
python -m pc_scraping scrape --max-pages 3          # quick test run
python -m pc_scraping scrape --bench-only           # only refresh benchmark scores
python -m pc_scraping scrape --battery-only         # only read the batteries still unknown

python -m pc_scraping best --max-price 1200   # best deals in the terminal
python -m pc_scraping drops --min-drop 15     # laptops whose price just fell by 15 % or more
python -m pc_scraping coverage                # which CPUs/GPUs have no benchmark match
python -m pc_scraping stats                   # database size and last scrapes
python -m pc_scraping web                     # web app: writes site/index.html and opens it
python -m pc_scraping app                     # dashboard (same as: streamlit run app.py)
```

Run `scrape` regularly (e.g. once a day with cron or the Windows Task Scheduler) to build the price history.

## Storage

Everything lives in one SQLite file, `data/pc_scraping.sqlite`:

| Table | Content |
|---|---|
| `laptops` | one row per offer page: specs, source site, first and last day seen |
| `prices` | one row **only when the price or cheapest shop changes** |
| `scrapes` | which site was scraped on which day |
| `batteries` | battery capacity in Wh, read once on each comparez-malin product page |
| `benchmarks` | latest score per chip and benchmark |

The 17 old daily CSV snapshots (22 MB, ~36,000 rows) became 8,800 price rows in a 2.6 MB database.
`python -m pc_scraping import-csv` re-imports CSVs in the old format if you have more of them.

`python -m pc_scraping import-history aws-laptops-backup.tar.xz` adds the daily files saved by the AWS scraper
(a folder works too). Days already stored are skipped, so it can be run again. Scrapes that found under half of
a normal day count as partial: their prices are kept, but a laptop missing from them is not treated as withdrawn.

## Price drops

A laptop is flagged when its current price is at least *N* % below its highest price over the last 30 days
(the price in force at the start of the window counts), and the drop happened in the last 7 days.
All three numbers are settings, in the CLI and in the dashboard.

## Web app

`python -m pc_scraping web` turns the database into one page, `site/index.html` (in French). It needs no server
and costs nothing to run: open it with a double click, or put the file on any static host. Run it again after a
scrape to refresh the data.

* **Price scale**: every laptop by price and score. Drag the orange marker to set your budget.
* **Uses**: gaming, office, photo/video or battery life re-rank the list, or set the nine weights yourself.
* **Filters**: search, brand, RAM, screen size, measured chips only, price drops only.
* **Laptop sheet**: specs, sub-scores, price history and a link to the offer.

The page is `web/index.html`; `web/logic.js` repeats the maths of `scoring.py` in the browser, and a test checks
that both give the same results (it needs Node.js, and is skipped without it).

## Dashboard

* **Best deals**: the laptops under your budget, sorted by value, with a link to the cheapest offer.
* **Price drops**: laptops whose price just fell, with their score and value.
* **What matters to you**: one slider per criterion, so a gamer and an office user get different rankings.
* **Score vs price**: every laptop against the curve of what each price usually buys.
* **Price history**: price of the selected laptops over time.
* **Benchmark coverage**: CPUs/GPUs that could not be matched, to fix with an override.

## How the score works

| Criterion | Source | Scale |
|---|---|---|
| GPU | PassMark G3D Mark + Notebookcheck 3DMark Time Spy + Notebookcheck rating (covers Apple GPUs) | each log-scaled between the 2nd and 98th percentile of listed laptops, then averaged |
| CPU multi-thread | PassMark CPU Mark + Notebookcheck Cinebench R23 Multi | same |
| CPU single-thread | PassMark single-thread + Notebookcheck Cinebench R23 Single | same |
| CPU efficiency | PassMark CPU Mark per watt | same |
| RAM, storage | listing | sigmoid, most reward for the first gigabytes |
| Resolution | listing | log of pixels, 1366×768 → 0, 3840×2400 → 1 |
| Battery life | comparez-malin product page | estimated hours of web browsing, 3 h → 0, 24 h → 1 (log); weight 0 by default |
| Screen quality | listing | panel type (OLED > IPS > VA > TN) and refresh rate (60 → 165 Hz) |

The final score is the weighted mean (default weights favour the GPU, as before). Missing benchmarks are
estimated (low for an unknown GPU, median otherwise) and lower the **Coverage** column, so you can
filter on laptops whose CPU and GPU were really found.

Notebookcheck's numbers are averages measured on the laptops it reviewed, and it covers chips PassMark names
badly (Apple, Snapdragon, recent Intel integrated graphics). When a chip is in both, the two are averaged.

Battery life is an estimate: the capacity divided by the usual consumption of the laptop's chip family
(`battery.py`). Ledenicheur gives no capacity, so laptops listed only there have none; they get the median score.
The first `scrape` reads about 2,000 product pages; later ones only read the new laptops.

**Value** = score − the median score of laptops at the same price, refitted on every run.

When a listing leaves the GPU empty (frequent on Ledenicheur), it is taken from the model name ("… RTX 5060"),
else from other listings with the same CPU (its integrated GPU), else from the Apple chip. Listings under 50 €
(sleeves, chargers) are ignored.

A price below 30 % of the median price of fully benchmarked laptops with similar GPU and CPU scores
(e.g. an RTX 4070 laptop at 125 € on a marketplace) is flagged as **suspicious** and left out of best deals and price drops unless you ask for it
(`--include-suspicious`, or the toggle in the dashboard).

When both sites list the same laptop (same manufacturer reference in the name, e.g. `TUF507RW-HN071W`), it
appears once: specs from the more detailed listing, price and link from the cheaper offer.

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
  ledenicheur.py scrape the ledenicheur listing (embedded JSON)
  benchmarks.py  scrape PassMark charts
  notebookcheck.py  scrape Notebookcheck benchmark lists
  db.py          SQLite storage
  history.py     price drops and price history
  battery.py     read battery capacities, estimate battery life
  specs.py       parse RAM, storage, screen, resolution strings
  matching.py    match CPU/GPU names to PassMark names
  scoring.py     sub-scores, final score, value, best deals
  pipeline.py    scrape → save → load → merge sites → score
  cli.py         command line
  webapp.py      database → web app
web/             the web app's page and scoring code
app.py           Streamlit dashboard
tests/           pytest suite, with real HTML from both sites as fixtures
data/            the SQLite database (and an older pc_info.csv export)
notebooks/       exploration notebooks (not used by the package)
```

Run the tests with `python -m pytest`.
