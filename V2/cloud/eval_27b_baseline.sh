#!/usr/bin/env bash
# Prompting-only MedGemma 27B baseline on the 50 AgentClinic-MedQA validation cases, frozen protocol (default: chat).
# Serves 27B with vLLM TP=2 on GPUs 0,1 (port 8102); patient/measurement/moderator = the existing Qwen3-8B aux on
# :8101 (V2/cloud/serve_aux.sh). Same run_eval.py and decoding as the Spark 4B baseline (doctor temp 0.05, 200 tok).
# Usage: WORK=/workspace [SKY=/root/local/SkyRL M=/root/local/models] [FMT=chat] bash V2/cloud/eval_27b_baseline.sh
set -euo pipefail
WORK="${WORK:-/workspace}"; SKY="${SKY:-$WORK/SkyRL}"; PY="$SKY/.venv/bin/python"; M="${M:-$WORK/models}"
export PATH="$SKY/.venv/bin:$PATH"   # ninja etc. for vLLM/FlashInfer JIT kernels (TP>1 all-reduce)
FMT="${FMT:-chat}"; WORKERS="${WORKERS:-16}"; REPO="$WORK/rl-gains-in-clinical-tasks"; LOG="$WORK/logs"; mkdir -p "$LOG"
curl -sf localhost:8101/v1/models >/dev/null || { echo "Qwen aux (:8101) down" >&2; exit 1; }
if ! curl -sf localhost:8102/v1/models >/dev/null; then
  CUDA_VISIBLE_DEVICES=0,1 "$PY" -m vllm.entrypoints.openai.api_server --model "$M/medgemma-27b-text-it" \
    --served-model-name base27b --host 127.0.0.1 --port 8102 --dtype bfloat16 --seed 1 --tensor-parallel-size 2 \
    --max-model-len 16384 --gpu-memory-utilization 0.85 --max-num-batched-tokens 8192 > "$LOG/serve_27b.log" 2>&1 &
  echo $! > "$LOG/serve_27b.pid"
  t0=$(date +%s); until curl -sf localhost:8102/v1/models >/dev/null; do sleep 10; kill -0 "$(cat "$LOG/serve_27b.pid")" || { tail -20 "$LOG/serve_27b.log"; exit 1; }; done
  echo "27B server up in $(( $(date +%s) - t0 ))s"
fi
cd "$REPO"; export PYTHONPATH="$REPO" AGENTCLINIC_DIR="$WORK/v2_bench/AgentClinic"
t1=$(date +%s)
"$PY" -m tasks.v2_agentclinic.run_eval --split validation --workers "$WORKERS" \
  --doctor-url http://127.0.0.1:8102/v1 --doctor-model base27b --doctor-family gemma \
  --env-url http://127.0.0.1:8101/v1 --env-model local-aux --env-family qwen \
  --format "$FMT" --label "val50_27b_$FMT" --out "$WORK/results/v2_agentclinic/val50_27b_$FMT.jsonl" \
  > "$LOG/eval_27b_$FMT.log" 2>&1
echo "eval wall $(( $(date +%s) - t1 ))s"; tail -30 "$LOG/eval_27b_$FMT.log" | grep -E '"(n|accuracy|forced_commit_rate|autonomous_commit_rate|test_use_rate|mean_questions|repeat_episode_rate)"'
