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

1. Paste `scraper/lambda_function.py` into the function's Code tab and click **Deploy**.
2. Click **Test**. The log should say "Found about 200 pages" and "Successfully uploaded" twice.
   If it stops with `AccessDenied`, the function's role may not write to the `history/` folder.

To go back, paste the previous version of the file from git and deploy it. Then delete
`laptops/laptops_latest.csv`, because `scraping_analysis` would keep reading it.

## Discord alerts

After each scrape, the function sends one Discord message with the **new** really good deals (5 at most, best first).
It sends nothing on a day without any. A deal is announced again only if it gets 5 % cheaper.

A laptop counts as a really good deal when it is either:
- 55 % below the median price of the laptops listed that day with the same CPU, GPU and RAM (at least 5 of them), or
- 50 % below its own median price of the last 30 days, without being dearer than those similar laptops.

The bar is high on purpose, for about one alert a month: on 17 scrapes from 19 November 2023 to 6 January 2024,
3 laptops passed it, in 4 alerts (one fell further). That period includes Black Friday and Christmas. Lower the two percentages to get more.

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
| `ALERT_MIN_DISCOUNT` | 55 | % below similar laptops |
| `ALERT_MIN_DROP` | 50 | % below its own usual price |
| `ALERT_MAX_PRICE` | none | ignore laptops above this price in euros |
| `ALERT_MIN_RAM` | none | ignore laptops with less RAM, in GB |

Without `DISCORD_WEBHOOK_URL`, the alerts are off. A Discord problem is logged, but never stops the scrape.

## Test

```bash
python -m pytest aws/tests
```
