# Code that runs on AWS

`scraper/lambda_function.py` is the Lambda function `scraping-bucket-aurelien` (region eu-north-1), which runs
every morning before `scraping_analysis`. Nothing deploys it automatically.

| File in the `pc-scraped` bucket | Content |
|---|---|
| `laptops/laptops_latest.csv` | today's laptops, overwritten every day; read by `scraping_analysis` |
| `history/laptops_YYYY-MM-DD.csv.gz` | one compressed copy per day |
| `benchmarks/{cpu,gpu}_bench_latest.csv` | last scores received, overwritten |

Older `laptops_YYYY-MM-DD.csv` files are left as they are.

## Deploy

1. Paste `scraper/lambda_function.py` into the function's Code tab and click **Deploy**.
2. Click **Test**. The log should say "Found about 200 pages" and "Successfully uploaded" twice.
   If it stops with `AccessDenied`, the function's role may not write to the `history/` folder.

To go back, paste the previous version of the file from git and deploy it. Then delete
`laptops/laptops_latest.csv`, because `scraping_analysis` would keep reading it.

## Test

```bash
python -m pytest aws/tests
```
