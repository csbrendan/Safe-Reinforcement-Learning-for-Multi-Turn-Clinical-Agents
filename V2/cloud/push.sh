#!/usr/bin/env bash
# Runs on Spark 2. Copies what the node can't fetch publicly: the SD-Bench clone (public repo, but its 432 MB costing
# data + local patches live here) WITHOUT any mimic/ or nejm/ case folders, and the S3 credentials file.
# Usage: HOST=user@ip [PORT=22] [WORK=/workspace] bash V2/cloud/push.sh
set -euo pipefail
: "${HOST:?HOST=user@ip}"; PORT="${PORT:-22}"; WORK="${WORK:-~}"
SSH="ssh -p $PORT -o StrictHostKeyChecking=accept-new"
$SSH "$HOST" "mkdir -p $WORK/v2_bench $WORK/.secrets && chmod 700 $WORK/.secrets"
rsync -az -e "$SSH" --delete --exclude 'data/processed_case_data/mimic/' --exclude 'data/processed_case_data/nejm/' \
  --exclude '.venv/' ~/v2_bench/sdbench/ "$HOST:$WORK/v2_bench/sdbench/"
[[ -f ~/.secrets/cloud_s3.env ]] && rsync -a -e "$SSH" --chmod=F600 ~/.secrets/cloud_s3.env "$HOST:$WORK/.secrets/"
echo "pushed. HF_TOKEN is NOT copied: export it in the node's shell (read -s HF_TOKEN; export HF_TOKEN)."
