#!/bin/bash
# AgentClinic servers on Spark 2 for the base-model baselines (2026-11-29).
# No watchdog/thermal governor: the user waived it for Spark 2 only. Spark 1 keeps the governor
# (V2/hw_stability/serve_spark2.sh). Run V2/hw_stability/telemetry.py alongside so temperatures are on record.
# Run under tmux:  tmux new -d -s ac_srv V2/agentclinic_runs/serve_spark2_nogov.sh
LOGDIR=${LOGDIR:-$HOME/v2_hw/serve_ac_nogov}; mkdir -p "$LOGDIR"; cd "$LOGDIR"
V=~/spark1/.venv/bin/vllm; M=~/v2_bench/models
# patient / measurement / moderator (fixed across arms)
$V serve $M/qwen3-8b --host 127.0.0.1 --port 8101 --dtype bfloat16 --seed 1 --max-model-len 32768 \
  --served-model-name local-aux --gpu-memory-utilization 0.50 --max-num-batched-tokens 8192 > qwen.log 2>&1 &
until curl -sf localhost:8101/v1/models >/dev/null; do sleep 5; done
# doctor (text-only MedGemma 4B, eos [1, 106])
$V serve $M/medgemma4b_text_v2stop --host 127.0.0.1 --port 8100 --dtype bfloat16 --seed 1 --max-model-len 16384 \
  --served-model-name base --gpu-memory-utilization 0.25 --max-num-batched-tokens 8192 > medgemma.log 2>&1 &
wait
