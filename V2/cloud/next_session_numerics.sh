#!/usr/bin/env bash
# Next approved GPU session (RunPod 4x H100): numerics + checkpoint validation. NOT run yet; needs Brendan's go-ahead.
# Prereqs on the pod: stage_local.sh (SkyRL env + medgemma4b_text + medgemma-27b-text-it), serve_aux.sh (Qwen3-8B).
# Estimated: stage A ~25 min, B ~30 min, C ~30 min, plus ~15 min staging => ~1.7 h ~ $30 at $17.59/hr.
# Usage: WORK=/workspace SKY=/root/local/SkyRL M=/root/local/models bash V2/cloud/next_session_numerics.sh A|B|C
#   A  4B log-prob gap: FA3 (default) vs FA2 vs TRITON_ATTN, 1 step each, TIS off, mismatch metrics on
#   B  27B mismatch + TIS distortion + sync/grad integrity: TIS off vs TIS token cap 2.0, 10 steps each, same seed/data, KL 0.001
#   C  27B adapter-only checkpoint recovery: 6 steps, ckpt every 2, SIGKILL mid-step 4, resume, compare ckpt size
# Readout: python V2/cloud/skyrl_step_metrics.py <logs> (mm/* columns), against V2/cloud/numerics_acceptance.md
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"; WORK="${WORK:-/workspace}"; M="${M:-$WORK/models}"
COMMON27="ENV=agentclinic MODEL=$M/medgemma-27b-text-it NT=3 TP=1 BATCH=6 NSAMP=8 GPU_UTIL=0.90 MAX_MODEL_LEN=8192 MAX_INPUT=7800 KL_COEF=0.001 MISMATCH_METRICS=1"
COMMON4="ENV=agentclinic MODEL=$M/medgemma4b_text NT=3 TP=1 BATCH=3 NSAMP=4 GPU_UTIL=0.6 MISMATCH_METRICS=1 KL_COEF=0 CKPT_INT=-1"
run() { env "$@" bash "$D/run_skyrl.sh" || echo "run failed: $*"; }
case "${1:?stage A|B|C}" in
  A)
    run $COMMON4 RUN=num4b_fa3 STEPS=1
    run $COMMON4 RUN=num4b_fa2 STEPS=1 VLLM_FA_VERSION=2
    run $COMMON4 RUN=num4b_triton STEPS=1 VLLM_ATTN_BACKEND=TRITON_ATTN
    python3 "$D/skyrl_step_metrics.py" "$WORK"/logs/num4b_*_1_none.log
    echo "Decision: a backend with mm/abs_logp_diff_mean <= 0.05 becomes the 4B rollout backend (record it)." ;;
  B)
    run $COMMON27 RUN=num27b_tis_off STEPS=10 CKPT_INT=-1 TIS=none
    run $COMMON27 RUN=num27b_tis_on  STEPS=10 CKPT_INT=-1 TIS=token TIS_CAP=2.0
    python3 "$D/skyrl_step_metrics.py" "$WORK"/logs/num27b_tis_*_10_none.log
    echo "Accept TIS if mm/tis_loss_rel_change <= 0.02, mm/tis_weight_abs_dev <= 0.05, and KL/grad-norm/entropy/reward"
    echo "agree within run-to-run noise (rollouts are sampled independently, so compare the distributions, not steps)." ;;
  C)
    rm -rf "$WORK/ckpts/num27b_adapter"
    ( env $COMMON27 RUN=num27b_adapter STEPS=6 CKPT_INT=2 ADAPTER_ONLY_CKPT=1 bash "$D/run_skyrl.sh" ) &
    until [[ "$(sed 's/\x1b\[[0-9;]*m//g' "$WORK/logs/num27b_adapter_6_none.log" 2>/dev/null | grep -cE "Finished: .step., time cost")" -ge 3 ]]; do sleep 15; done
    sleep 20; echo "SIGKILL at $(date -Is), latest ckpt $(cat "$WORK/ckpts/num27b_adapter/latest_ckpt_global_step.txt")"
    pkill -9 -f "V2[.]skyrl[.]main_agentclinic" || true; "${SKY:-$WORK/SkyRL}/.venv/bin/ray" stop --force >/dev/null 2>&1 || true
    wait || true
    run $COMMON27 RUN=num27b_adapter STEPS=6 CKPT_INT=2 ADAPTER_ONLY_CKPT=1 RESUME=latest
    grep -h "v2-adapter-ckpt\|Resuming from global_step" "$WORK"/logs/num27b_adapter_6_*.log "$WORK"/logs/skyrl/infra-*.log | sort -u | head
    du -sh "$WORK"/ckpts/num27b_adapter/global_step_* ; cat "$WORK/ckpts/num27b_adapter/global_step_2/adapter_only.json" | head -c 300; echo
    echo "Pass: resume at step 2 or 4, finishes step 6, '[v2-adapter-ckpt] patched' in worker logs, ckpt ~1 GB (vs 56 GB)." ;;
esac
