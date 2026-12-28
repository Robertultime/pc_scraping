# Code that runs on AWS

`scraper/lambda_function.py` is the Lambda function `scraping-bucket-aurelien` (region eu-north-1), which runs
every morning before `scraping_analysis`. Nothing deploys it automatically.

| File in the `pc-scraped` bucket | Content |
|---|---|
| `laptops/laptops_latest.csv` | today's laptops, overwritten every day; read by `scraping_analysis` |
| `history/laptops_YYYY-MM-DD.csv.gz` | one compressed copy per day |
| `benchmarks/{cpu,gpu}_bench_latest.csv` | last scores received, overwritten |
| `alerts/sent.json` | deals already announced on Discord, a few KB |
| `alerts/batteries.json` | battery capacities already read, a few KB |
| `webapp/pc_scraping.sqlite.gz` | the web app's database, 2 MB, overwritten every day |
| `webapp/index.html.gz` | the web app's page, 0.4 MB, overwritten every day |

Older `laptops_YYYY-MM-DD.csv` files are left as they are.

## Deploy

1. In the function's Code tab, paste `scraper/lambda_function.py`, add `scraper/cpu_scores.csv` as a new file next to it,
   and click **Deploy**.
2. Click **Test**. The log should say "Found about 200 pages" and "Successfully uploaded" twice.
   If it stops with `AccessDenied`, the function's role may not write to the `history/` folder.

To go back, paste the previous version of the file from git and deploy it. Then delete
`laptops/laptops_latest.csv`, because `scraping_analysis` would keep reading it.

## Discord alerts

After each scrape, the function sends one Discord message with the **new** deals (5 at most, best first). A deal is
announced again only if it gets 5 % cheaper. If 7 days pass without any message, it sends a short one instead: how many
laptops were checked, and the closest one. No message at all for more than a week means that something is broken.

**Really good deal.** The laptops in the running cost 1,200 to 2,000 € and have at least 32 GB of RAM (85 of the 1,969
laptops of 20 December 2026). One of them is announced when it has all of these:
- a CPU score among the best 10 % of the laptops in the running,
- an estimated battery life among their best 20 %,
- a price 25 % below the median of the laptops listed that day with the same CPU, GPU and RAM (at least 5 of them), or
  25 % below its own median price of the last 30 days without being dearer than those similar laptops.

**Ultimate deal.** Any laptop with at least 32 GB of RAM whose price is 70 % below normal, when that normal price is
1,200 € or more. CPU and battery do not count. Such a price is often a mistake or a doubtful seller, so the message says
to check it.

**CPU scores** are the PassMark CPU Marks of 20 December 2026, in `scraper/cpu_scores.csv`. A CPU missing from this file
is never announced as a really good deal; the log lists them ("CPUs without a score"), so that they can be added.

**Battery life** is an estimate. The site gives the capacity in Wh on each product page, but rarely the life. The function
reads the page of each laptop in the running once, then divides the capacity by the usual consumption of that kind of
laptop (`BROWSING_WATTS`, from Notebookcheck's Wi-Fi tests, with a few guesses). Two laptops of the same kind can still
differ a lot, by their screen for example.

To turn the alerts on:
1. In Discord, open the channel's settings, then **Integrations > Webhooks > New Webhook > Copy Webhook URL**.
2. In the function's **Configuration > Environment variables**, add `DISCORD_WEBHOOK_URL` with that address.
   Treat it like a password: anyone who has it can post in the channel. Never commit it.
3. Run a **Test** with the event `{"test_alert": true}`. It posts a short message without scraping.
4. Run a normal **Test**. If the log says "Discord alerts failed: ... AccessDenied", the function's role needs
   `s3:GetObject` and `s3:PutObject` on `pc-scraped/*`, and `s3:ListBucket` on `pc-scraped`.

| Optional variable | Default | Meaning |
|---|---|---|
| `ALERT_MIN_PRICE` | 1200 | lowest price, in euros |
| `ALERT_MAX_PRICE` | 2000 | highest price, in euros |
| `ALERT_MIN_RAM` | 32 | least RAM, in GB |
| `ALERT_CPU_TOP` | 10 | best % by CPU score |
| `ALERT_BATTERY_TOP` | 20 | best % by estimated battery life |
| `ALERT_MIN_DISCOUNT` | 25 | % below similar laptops |
| `ALERT_MIN_DROP` | 25 | % below its own usual price |
| `ALERT_ULTIMATE_DISCOUNT` | 70 | % below the normal price for an ultimate deal |

Without `DISCORD_WEBHOOK_URL`, the alerts are off. A Discord problem is logged, but never stops the scrape.

## Web app

`webapp/lambda_function.py` is a second function. A schedule starts it every morning after the scrape: it adds the new
files of `history/` to the database, reads the batteries of the new laptops and rebuilds the page. Its function URL
shows that page, and **anyone who has the address can open it**. A visit only reads the page; it cannot start an update.

1. Run `python aws/webapp/package.py`. It writes two files into `aws/webapp/build/`.
2. In the `pc-scraped` bucket, create a `webapp/` folder and upload `pc_scraping.sqlite.gz` there. Do this **once**:
   uploading it again later would drop the batteries read since.
3. Create a function in eu-north-1 with the Python version and the layers of `scraping-bucket-aurelien` (pandas,
   requests, bs4). Upload `function.zip`, then set 512 MB of memory and a timeout of 5 minutes.
4. Its role needs `s3:GetObject` and `s3:PutObject` on `pc-scraped/webapp/*`, `s3:GetObject` on `pc-scraped/history/*`
   and `pc-scraped/alerts/batteries.json`, and `s3:ListBucket` on `pc-scraped`. It needs nothing else.
5. Click **Test** with the event `{}`. The log should end with "page of 2.4 MB saved".
6. Add a schedule (EventBridge) at 7:30, half an hour after the scrape.
7. In **Configuration > Function URL**, create a URL with the auth type `NONE`. Open it: the page shows.

**Cost.** One update and a few hundred visits a day stay inside Lambda's monthly free tier (1 million requests and
400,000 GB-seconds), and the two files take 2.4 MB. As the page is public, each running copy of the function stops
sending it after `VIEWS_PER_DAY` visits (500, about 0.2 GB). This limits the traffic but is not a hard cap on the bill:
the refusals are requests too. To take the page offline at once, delete the function URL.

**Not updated.** The Ledenicheur prices and the PassMark and Notebookcheck scores stay those of the uploaded database.
A change to `web/` or `pc_scraping/` reaches the page only after a new `function.zip` is uploaded.

## Test

```bash
python -m pytest aws/tests
```
