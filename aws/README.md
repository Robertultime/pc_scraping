# Code that runs on AWS

`scraper/lambda_function.py` is the Lambda function `scraping-bucket-aurelien` (region eu-north-1), which runs
every morning before `scraping_analysis`. Nothing deploys it automatically.

| File in the `pc-scraped` bucket | Content |
|---|---|
| `laptops/laptops_latest.csv` | today's laptops, overwritten every day; read by `scraping_analysis` |
| `history/laptops_YYYY-MM-DD.csv.gz` | one compressed copy per day |
| `benchmarks/{cpu,gpu}_bench_latest.csv` | last scores received, overwritten |
| `alerts/sent.json` | deals already announced on Discord, a few KB |

Older `laptops_YYYY-MM-DD.csv` files are left as they are.

## Deploy

1. In the function's Code tab, paste `scraper/lambda_function.py`, add `scraper/cpu_scores.csv` as a new file next to it,
   and click **Deploy**.
2. Click **Test**. The log should say "Found about 200 pages" and "Successfully uploaded" twice.
   If it stops with `AccessDenied`, the function's role may not write to the `history/` folder.

To go back, paste the previous version of the file from git and deploy it. Then delete
`laptops/laptops_latest.csv`, because `scraping_analysis` would keep reading it.

## Discord alerts

After each scrape, the function sends one Discord message with the **new** really good deals (5 at most, best first).
It sends nothing on a day without any. A deal is announced again only if it gets 5 % cheaper.

Only laptops that meet all of these count:
- a price from 1,200 to 2,000 €,
- at least 32 GB of RAM,
- one of the best CPUs: the top 25 % of the CPU scores among the laptops listed that day.

Such a laptop is a really good deal when it is either:
- 30 % below the median price of the laptops listed that day with the same CPU, GPU and RAM (at least 5 of them), or
- 30 % below its own median price of the last 30 days, without being dearer than those similar laptops.

This should give about one alert a month, but the estimate is rough: 4 alerts on 17 scrapes from 19 November 2023 to
6 January 2024, Black Friday and Christmas included. Only 12 of the 1,969 laptops of 20 December 2026 meet the three conditions.

The CPU scores are the PassMark CPU Marks of 20 December 2026, in `scraper/cpu_scores.csv`. The function never announces
a CPU that is missing from this file; its log lists them ("CPUs without a score"), so that they can be added.

Prices below 30 % of the usual one are taken for listing errors and ignored.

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
| `ALERT_CPU_TOP` | 25 | % of laptops, by CPU score, that can be announced |
| `ALERT_MIN_DISCOUNT` | 30 | % below similar laptops |
| `ALERT_MIN_DROP` | 30 | % below its own usual price |

Without `DISCORD_WEBHOOK_URL`, the alerts are off. A Discord problem is logged, but never stops the scrape.

## Test

```bash
python -m pytest aws/tests
```
