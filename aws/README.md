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
| `site/index.html` | the web app's page, 0.4 MB compressed, overwritten every day; the only file visitors can read |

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

`webapp/lambda_function.py` is a second function, `laptop-webapp`. A schedule starts it every morning, 30 minutes after
the scrape: it adds the new files of `history/` to the database, reads the batteries of the new laptops, rebuilds the
page and saves it in `site/`. CloudFront shows that page to **anyone who has the address**. Visitors never start the
function, and the rest of the bucket stays private.

In AWS CloudShell (region eu-north-1), from a copy of this repository:

```bash
aws/webapp/deploy.sh function   # database, role, function and schedule
aws lambda invoke --region eu-north-1 --function-name laptop-webapp --cli-read-timeout 310 /dev/stdout   # first page
aws/webapp/deploy.sh site       # public address, still switched off, and its Free plan
aws pricing-plan-manager list-subscriptions --region us-east-1   # wait until the plan is active
aws/webapp/deploy.sh open ID    # switches the address on
```

After a change in `web/` or `pc_scraping/`, `aws/webapp/deploy.sh code` sends the new code.

**Cost.** The address uses the [CloudFront Free plan](https://docs.aws.amazon.com/AmazonCloudFront/latest/DeveloperGuide/flat-rate-pricing-plan.html):
0 $ a month, without extra charges whatever the traffic. The allowance is 1 million requests and 100 GB a month; far
above it, for months, AWS may slow the page down but does not bill it. Requests over 100 in 5 minutes from one IP
address are blocked. The plan has to stay attached: without it, traffic and the firewall are billed by use. The daily
update stays inside Lambda's free tier.

To take the page offline, disable the `laptop-webapp` distribution in CloudFront. To remove everything, cancel its plan
first, then delete the distribution and the `laptop-webapp` web ACL.

**Not updated.** The Ledenicheur prices and the PassMark and Notebookcheck scores stay those of the first database.

## Test

```bash
python -m pytest aws/tests
```
