#!/usr/bin/env bash
# Aux servers on the LAST GPU of the node (training uses the others): Qwen3-8B (gatekeeper/judge/pricer, = Spark's
# local-aux) and a frozen MedGemma 4B reader for arm C's gather credit. Run under tmux:  tmux new -d -s aux V2/cloud/serve_aux.sh
set -euo pipefail
WORK="${WORK:-$HOME}"; SKY="${SKY:-$WORK/SkyRL}"; PY="$SKY/.venv/bin/python"; M="${M:-$WORK/models}"; LOG="$WORK/logs"; mkdir -p "$LOG"
export PATH="$SKY/.venv/bin:$PATH"   # ninja etc. for vLLM/FlashInfer JIT kernels (TP>1 all-reduce)
AUX_GPU="${AUX_GPU:-$(( $(nvidia-smi -L | wc -l) - 1 ))}"
CUDA_VISIBLE_DEVICES=$AUX_GPU "$PY" -m vllm.entrypoints.openai.api_server --model "$M/qwen3-8b" --served-model-name local-aux \
  --host 127.0.0.1 --port 8101 --dtype bfloat16 --seed 1 --max-model-len 32768 --gpu-memory-utilization 0.55 \
  --max-num-batched-tokens 8192 > "$LOG/qwen.log" 2>&1 &
until curl -sf localhost:8101/v1/models >/dev/null; do sleep 5; done
CUDA_VISIBLE_DEVICES=$AUX_GPU "$PY" -m vllm.entrypoints.openai.api_server --model "$M/medgemma4b_text" --served-model-name base \
  --host 127.0.0.1 --port 8100 --dtype bfloat16 --seed 1 --max-model-len 16384 --gpu-memory-utilization 0.30 \
  --max-num-batched-tokens 8192 > "$LOG/reader.log" 2>&1 &
until curl -sf localhost:8100/v1/models >/dev/null; do sleep 5; done
echo "aux servers up on GPU $AUX_GPU"; wait
