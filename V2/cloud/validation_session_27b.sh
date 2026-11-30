#!/usr/bin/env bash
# 27B validation session (approved by Brendan 2026-11-29, ~$60): numerics, direct weight sync, training integrity,
# checkpoint recovery, headroom probes. NOT a formal experiment: adapters are disposable, validation cases only.
# Plan + pass criteria: V2/agentclinic_27b_rl_plan.md section 3; thresholds: V2/cloud/numerics_acceptance.md.
# Prereqs on the pod: stage_local.sh (SkyRL env + medgemma-27b-text-it + qwen3-8b), tmux aux server (serve_aux.sh).
# Usage: WORK=/workspace SKY=/root/local/SkyRL M=/root/local/models bash V2/cloud/validation_session_27b.sh <stage>
#   N1      mismatch + TIS: 10 steps TIS off, 10 steps TIS token cap 2.0, both with SYNC_CHECK (snapshots + dumps)
#   CANARY  sync canary: 4 steps at LR 2e-4 so adjacent syncs differ clearly (staleness by one sync is detectable)
#   REPLAY  direct weight-sync replay (fresh vLLM) on N1 tis_off and CANARY + snapshot integrity checks
#   N4      adapter-only checkpoint recovery: ckpt every 2, SIGKILL during step 5, resume, byte-compare restored weights
#   PROBES  27B base: support@12 (T=1.0), C0/C2/C3 information conditions, prefix re-ask (stopping + fixed budget)
#   ALL     N1 CANARY REPLAY N4 PROBES in order
# Readout: python V2/cloud/skyrl_step_metrics.py <logs>; JSON reports under $WORK/results/v2_validation/.
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"; WORK="${WORK:-/workspace}"; M="${M:-$WORK/models}"; SKY="${SKY:-$WORK/SkyRL}"
PY="$SKY/.venv/bin/python"; REPO="$WORK/rl-gains-in-clinical-tasks"; OUT="$WORK/results/v2_validation"; mkdir -p "$OUT"
export PATH="$SKY/.venv/bin:$PATH" PYTHONPATH="$REPO" AGENTCLINIC_DIR="$WORK/v2_bench/AgentClinic"
BASE27="$M/medgemma-27b-text-it"
COMMON27="ENV=agentclinic MODEL=$BASE27 NT=3 TP=1 BATCH=6 NSAMP=8 GPU_UTIL=0.90 MAX_MODEL_LEN=8192 MAX_INPUT=7800 KL_COEF=0.001 MISMATCH_METRICS=1"
run() { env $COMMON27 "$@" bash "$D/run_skyrl.sh" || echo "run failed: $*"; }
replay() {   # $1 run dir name (RUN_RESUME), remaining: steps
  local r="$1"; shift
  CUDA_VISIBLE_DEVICES=0 "$PY" "$D/diagnostics/sync_replay.py" --base "$BASE27" --snapshots "$WORK/sync/$r" \
    --dump "$WORK/export/$r/dumped_data" --steps "$@" --out "$OUT/sync_replay_$r.json" 2>&1 | grep -v "^INFO" | tail -20
}
stage() {
case "$1" in
  N1)
    run RUN=val27b_tis_off STEPS=10 CKPT_INT=-1 TIS=none SYNC_CHECK=1
    run RUN=val27b_tis_on  STEPS=10 CKPT_INT=-1 TIS=token TIS_CAP=2.0 SYNC_CHECK=1
    python3 "$D/skyrl_step_metrics.py" "$WORK"/logs/val27b_tis_*_10_none.log | tee "$OUT/n1_step_metrics.txt" ;;
  CANARY)
    run RUN=val27b_canary STEPS=4 CKPT_INT=-1 TIS=none SYNC_CHECK=1 LR=2.0e-4 ;;
  REPLAY)
    for r in val27b_tis_off_none val27b_tis_on_none val27b_canary_none; do
      "$PY" "$D/diagnostics/integrity_check.py" snapshots "$WORK/sync/$r" > "$OUT/integrity_snapshots_$r.json" \
        && echo "snapshots $r PASS" || echo "snapshots $r FAIL (see $OUT/integrity_snapshots_$r.json)"
    done
    replay val27b_canary_none 1 2 3 4
    replay val27b_tis_off_none 1 2 5 10 ;;
  N4)
    local r=val27b_ckpt; rm -rf "$WORK/ckpts/$r"
    ( env $COMMON27 RUN=$r STEPS=6 CKPT_INT=2 ADAPTER_ONLY_CKPT=1 SYNC_CHECK=1 bash "$D/run_skyrl.sh" ) &
    until [[ "$(cat "$WORK/ckpts/$r/latest_ckpt_global_step.txt" 2>/dev/null)" == 4 ]]; do sleep 10; done
    sleep 45; echo "SIGKILL at $(date -Is) during step 5; latest ckpt $(cat "$WORK/ckpts/$r/latest_ckpt_global_step.txt")"
    pkill -9 -f "V2[.]skyrl[.]main_agentclinic" || true; "$SKY/.venv/bin/ray" stop --force >/dev/null 2>&1 || true
    wait || true
    "$PY" "$D/diagnostics/integrity_check.py" ckpt "$WORK/ckpts/$r/global_step_4" 4 > "$OUT/integrity_ckpt4.json" \
      && echo "ckpt step 4 PASS" || echo "ckpt step 4 FAIL (see $OUT/integrity_ckpt4.json)"
    run RUN=$r STEPS=6 CKPT_INT=2 ADAPTER_ONLY_CKPT=1 SYNC_CHECK=1 RESUME=latest
    "$PY" "$D/diagnostics/integrity_check.py" resume "$WORK/sync/${r}_none" 4 "$WORK/sync/${r}_latest" \
      > "$OUT/integrity_resume.json" && echo "resume bytewise PASS" || echo "resume FAIL (see $OUT/integrity_resume.json)"
    grep -h "v2-adapter-ckpt\|Resuming from global_step" "$WORK"/logs/${r}_6_*.log | sort -u | head
    du -sh "$WORK"/ckpts/$r/global_step_* ;;
  PROBES)
    if ! curl -sf localhost:8102/v1/models >/dev/null; then
      CUDA_VISIBLE_DEVICES=0,1 "$PY" -m vllm.entrypoints.openai.api_server --model "$BASE27" --served-model-name base27b \
        --host 127.0.0.1 --port 8102 --dtype bfloat16 --seed 1 --tensor-parallel-size 2 --max-model-len 16384 \
        --gpu-memory-utilization 0.85 --max-num-batched-tokens 8192 > "$WORK/logs/serve_27b.log" 2>&1 &
      echo $! > "$WORK/logs/serve_27b.pid"
      until curl -sf localhost:8102/v1/models >/dev/null; do sleep 10; kill -0 "$(cat "$WORK/logs/serve_27b.pid")"; done
    fi
    cd "$REPO"; ARGS="--doctor-url http://127.0.0.1:8102/v1 --doctor-model base27b --doctor-family gemma --env-url http://127.0.0.1:8101/v1 --env-model local-aux"
    "$PY" -m tasks.v2_agentclinic.run_eval --split validation --workers 32 $ARGS --env-family qwen --format chat \
      --samples 12 --doctor-temperature 1.0 --label val50_27b_chat_T1_k12 --out "$OUT/p1_support_k12.jsonl" > "$WORK/logs/p1.log" 2>&1
    "$PY" -m tasks.v2_agentclinic.probes conditions --conds C0 C2 C3 $ARGS --out "$OUT/p2_conditions.jsonl" | tee "$WORK/logs/p2.log"
    "$PY" -m tasks.v2_agentclinic.probes prefix --budgets 0 1 2 4 6 8 12 99 $ARGS \
      --transcripts "$REPO/V2/agentclinic_runs/artifacts/2026-11-29/baselines/val50_27b_chat.jsonl" \
      --out "$OUT/p3_prefix_greedy.jsonl" | tee "$WORK/logs/p3.log"
    python3 -c "import json;s=json.load(open('$OUT/p1_support_k12.summary.json'));print({k:s[k] for k in s if 'support' in k or k in ('accuracy','mixed_outcome_cases','n')})"
    kill "$(cat "$WORK/logs/serve_27b.pid")" 2>/dev/null || true ;;
  ALL) for s in N1 CANARY REPLAY N4 PROBES; do echo "=== $s $(date -Is)"; stage "$s"; done ;;
  *) echo "stage N1|CANARY|REPLAY|N4|PROBES|ALL" >&2; exit 2 ;;
esac
}
stage "${1:?stage}"
