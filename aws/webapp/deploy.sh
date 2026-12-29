#!/usr/bin/env bash
# Creates the web app on AWS. Run once, in AWS CloudShell, from the repository: see aws/README.md.
#   deploy.sh function   the daily update: database, role, function, schedule
#   deploy.sh site       the public address: CloudFront on its Free plan, which never bills extra traffic
#   deploy.sh open ID    switches that address on, once the plan is active
#   deploy.sh code       after a change in the repository: new code only
set -euo pipefail
export AWS_PAGER="" AWS_DEFAULT_OUTPUT=text
HERE=$(cd "$(dirname "$0")" && pwd)
REGION=eu-north-1
BUCKET=pc-scraped
NAME=laptop-webapp
ACCOUNT=$(aws sts get-caller-identity --query Account)
TMP=$(mktemp -d)

update_code() {
  aws lambda update-function-code --region $REGION --function-name $NAME --zip-file "fileb://$HERE/build/function.zip" --query LastUpdateStatus
}

create_function() {
  # The function changes the database every day, so a second upload would lose what it added.
  if aws s3api head-object --bucket $BUCKET --key webapp/pc_scraping.sqlite.gz >/dev/null 2>&1; then
    echo "The database is already in the bucket: left as it is."
  else
    aws s3 cp --only-show-errors "$HERE/build/pc_scraping.sqlite.gz" s3://$BUCKET/webapp/pc_scraping.sqlite.gz
  fi

  cat > "$TMP/trust.json" <<J
{"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Action": "sts:AssumeRole", "Principal": {"Service": "lambda.amazonaws.com"}}]}
J
  cat > "$TMP/rights.json" <<J
{"Version": "2012-10-17", "Statement": [
  {"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject"], "Resource": "arn:aws:s3:::$BUCKET/webapp/pc_scraping.sqlite.gz"},
  {"Effect": "Allow", "Action": "s3:PutObject", "Resource": "arn:aws:s3:::$BUCKET/site/index.html"},
  {"Effect": "Allow", "Action": "s3:GetObject", "Resource": ["arn:aws:s3:::$BUCKET/history/*", "arn:aws:s3:::$BUCKET/alerts/batteries.json"]},
  {"Effect": "Allow", "Action": "s3:ListBucket", "Resource": "arn:aws:s3:::$BUCKET", "Condition": {"StringLike": {"s3:prefix": "history/*"}}},
  {"Effect": "Allow", "Action": ["logs:CreateLogStream", "logs:PutLogEvents"], "Resource": "arn:aws:logs:$REGION:$ACCOUNT:log-group:/aws/lambda/$NAME:*"}
]}
J
  aws iam create-role --role-name $NAME --assume-role-policy-document "file://$TMP/trust.json" --query Role.Arn
  aws iam put-role-policy --role-name $NAME --policy-name bucket-and-logs --policy-document "file://$TMP/rights.json"
  aws logs create-log-group --region $REGION --log-group-name /aws/lambda/$NAME
  aws logs put-retention-policy --region $REGION --log-group-name /aws/lambda/$NAME --retention-in-days 30
  sleep 12  # a new role takes a few seconds to be usable

  # Same Python and same libraries as the scraper.
  layers=$(aws lambda get-function-configuration --region $REGION --function-name scraping-bucket-aurelien --query 'Layers[].Arn')
  # shellcheck disable=SC2086
  aws lambda create-function --region $REGION --function-name $NAME --runtime python3.12 --handler lambda_function.lambda_handler \
    --role "arn:aws:iam::$ACCOUNT:role/$NAME" --memory-size 512 --timeout 300 --layers $layers \
    --zip-file "fileb://$HERE/build/function.zip" --query FunctionArn
  aws lambda wait function-active-v2 --region $REGION --function-name $NAME

  # 6:30 UTC, half an hour after the scrape.
  rule=$(aws events put-rule --region $REGION --name $NAME-daily --schedule-expression 'cron(30 6 * * ? *)' --query RuleArn)
  aws lambda add-permission --region $REGION --function-name $NAME --statement-id daily --action lambda:InvokeFunction \
    --principal events.amazonaws.com --source-arn "$rule" --query Statement >/dev/null
  aws events put-targets --region $REGION --rule $NAME-daily \
    --targets "Id=webapp,Arn=arn:aws:lambda:$REGION:$ACCOUNT:function:$NAME" --query FailedEntryCount
}

create_site() {
  # put-bucket-policy replaces the whole policy, so stop rather than erase one.
  if aws s3api get-bucket-policy --bucket $BUCKET >/dev/null 2>&1; then
    echo "The bucket already has a policy: add the CloudFront statement by hand." >&2; exit 1
  fi

  # Blocks an IP address above 100 requests in 5 minutes.
  cat > "$TMP/rules.json" <<J
[{"Name": "limit-per-ip", "Priority": 0, "Action": {"Block": {}},
  "Statement": {"RateBasedStatement": {"Limit": 100, "EvaluationWindowSec": 300, "AggregateKeyType": "IP"}},
  "VisibilityConfig": {"SampledRequestsEnabled": true, "CloudWatchMetricsEnabled": true, "MetricName": "limit-per-ip"}}]
J
  acl=$(aws wafv2 create-web-acl --region us-east-1 --scope CLOUDFRONT --name $NAME --default-action 'Allow={}' \
    --visibility-config SampledRequestsEnabled=true,CloudWatchMetricsEnabled=true,MetricName=$NAME \
    --rules "file://$TMP/rules.json" --query Summary.ARN)
  echo "$acl"

  # Every address shows the same cached page, so random addresses cannot reach the bucket.
  echo "function handler(event) { event.request.uri = '/index.html'; return event.request; }" > "$TMP/one-page.js"
  etag=$(aws cloudfront create-function --name $NAME --function-config Comment=one-page,Runtime=cloudfront-js-2.0 \
    --function-code "fileb://$TMP/one-page.js" --query ETag)
  one_page=$(aws cloudfront publish-function --name $NAME --if-match "$etag" --query FunctionSummary.FunctionMetadata.FunctionARN)
  oac=$(aws cloudfront create-origin-access-control --query OriginAccessControl.Id --origin-access-control-config \
    Name=$NAME,SigningProtocol=sigv4,SigningBehavior=always,OriginAccessControlOriginType=s3)

  # Created switched off: it opens only once the plan is active. The two long ids are AWS's own
  # "CachingOptimized" and "SecurityHeadersPolicy".
  cat > "$TMP/distribution.json" <<J
{"CallerReference": "$NAME", "Comment": "$NAME", "Enabled": false, "DefaultRootObject": "index.html", "HttpVersion": "http2and3",
 "IsIPV6Enabled": true, "WebACLId": "$acl",
 "Origins": {"Quantity": 1, "Items": [{"Id": "bucket", "DomainName": "$BUCKET.s3.$REGION.amazonaws.com", "OriginPath": "/site",
   "OriginAccessControlId": "$oac", "S3OriginConfig": {"OriginAccessIdentity": ""}}]},
 "DefaultCacheBehavior": {"TargetOriginId": "bucket", "ViewerProtocolPolicy": "redirect-to-https", "Compress": true,
   "CachePolicyId": "658327ea-f89d-4fab-a63d-7e88639e58f6", "ResponseHeadersPolicyId": "67f7725c-6f97-4210-82d7-5512b31e9d03",
   "FunctionAssociations": {"Quantity": 1, "Items": [{"EventType": "viewer-request", "FunctionARN": "$one_page"}]}}}
J
  id=$(aws cloudfront create-distribution --distribution-config "file://$TMP/distribution.json" --query Distribution.Id)
  arn="arn:aws:cloudfront::$ACCOUNT:distribution/$id"
  echo "Distribution $id created, switched off."

  # Only this distribution may read the bucket, and only the page.
  cat > "$TMP/policy.json" <<J
{"Version": "2012-10-17", "Statement": [{"Sid": "WebAppPage", "Effect": "Allow", "Principal": {"Service": "cloudfront.amazonaws.com"},
  "Action": "s3:GetObject", "Resource": "arn:aws:s3:::$BUCKET/site/index.html", "Condition": {"StringEquals": {"AWS:SourceArn": "$arn"}}}]}
J
  aws s3api put-bucket-policy --bucket $BUCKET --policy "file://$TMP/policy.json"
  aws pricing-plan-manager create-subscription --region us-east-1 --plan-family CloudFront --plan-tier FREE \
    --resource-arns "$arn" "$acl" --output json
  echo "Check that the plan is active, then run: deploy.sh open $id"
}

open_site() {
  aws cloudfront get-distribution-config --id "$1" --output json > "$TMP/now.json"
  python3 -c 'import json,sys; c=json.load(open(sys.argv[1]))["DistributionConfig"]; c["Enabled"]=True; json.dump(c,open(sys.argv[2],"w"))' "$TMP/now.json" "$TMP/open.json"
  etag=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["ETag"])' "$TMP/now.json")
  aws cloudfront update-distribution --id "$1" --if-match "$etag" --distribution-config "file://$TMP/open.json" \
    --query 'Distribution.[Status,DomainName]'
}

case "${1:-}" in
  function) python3 "$HERE/package.py" && create_function ;;
  site) create_site ;;
  open) open_site "$2" ;;
  code) python3 "$HERE/package.py" && update_code ;;
  *) sed -n '2,6p' "$0"; exit 1 ;;
esac
