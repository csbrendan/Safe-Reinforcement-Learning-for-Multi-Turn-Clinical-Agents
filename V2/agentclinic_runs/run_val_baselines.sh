#!/bin/bash
# Base MedGemma 4B on the 50 AgentClinic-MedQA validation cases: chat first (primary), then native (reference).
# Needs the servers from serve_spark2_nogov.sh. Resumable: rerun the same command to finish an interrupted run.
# Run under tmux:  tmux new -d -s ac_eval V2/agentclinic_runs/run_val_baselines.sh
set -u
cd "$(dirname "$0")/../.."
export PYTHONPATH=$PWD
OUT=results/v2_agentclinic; mkdir -p "$OUT"
COMMON="--split validation --workers ${WORKERS:-8} --doctor-url http://127.0.0.1:8100/v1 --doctor-model base
  --doctor-family gemma --env-url http://127.0.0.1:8101/v1 --env-model local-aux --env-family qwen"
for fmt in chat native; do
  ~/spark1/.venv/bin/python -m tasks.v2_agentclinic.run_eval $COMMON --format $fmt --label val50_base_$fmt \
    --out $OUT/val50_base_$fmt.jsonl >> $OUT/val50_base_$fmt.log 2>&1 || echo "$fmt FAILED" >> $OUT/val50.status
  echo "$fmt done $(date -Is)" >> $OUT/val50.status
done
