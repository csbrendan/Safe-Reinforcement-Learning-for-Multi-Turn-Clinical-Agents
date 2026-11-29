#!/usr/bin/env bash
# Runs on Spark 2. NOT needed for training or the smoke test: bootstrap.sh clones SD-Bench publicly. Use only to send
# the S3 credentials file, or the costing data for grounded re-pricing. Bulk uploads over Spark 2's Wi-Fi dropped
# repeatedly on 2026-11-29; prefer fetching on the node. Excludes mimic/ and nejm/; --no-owner for network volumes.
# Usage: HOST=user@ip [PORT=22] [WORK=/workspace] bash V2/cloud/push.sh
set -euo pipefail
: "${HOST:?HOST=user@ip}"; WORK="${WORK:-~}"
SSH="ssh ${PORT:+-p $PORT} -o StrictHostKeyChecking=accept-new"
$SSH "$HOST" "mkdir -p $WORK/v2_bench $WORK/.secrets && chmod 700 $WORK/.secrets"
rsync -az --partial --no-owner --no-group -e "$SSH" --delete --exclude 'data/processed_case_data/mimic/' --exclude 'data/processed_case_data/nejm/' \
  --exclude '.venv/' ~/v2_bench/sdbench/ "$HOST:$WORK/v2_bench/sdbench/"
[[ -f ~/.secrets/cloud_s3.env ]] && rsync -a -e "$SSH" --chmod=F600 ~/.secrets/cloud_s3.env "$HOST:$WORK/.secrets/"
echo "pushed. HF_TOKEN is NOT copied: export it in the node's shell (read -s HF_TOKEN; export HF_TOKEN)."
