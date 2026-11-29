#!/usr/bin/env bash
# 4B smoke + resume check (wraps run_skyrl.sh). Phase 1: 2 fresh steps, checkpoint each step. Phase 2: resume to step 3.
# Pass: both phases rc=0, phase 2 resumes at global step 2 and ends with latest ckpt step 3.
set -euo pipefail
D="$(dirname "$0")"; export RUN="${RUN:-smoke_4b}" ENV="${ENV:-sdbench}"
STEPS=2 RESUME=none   bash "$D/run_skyrl.sh"
STEPS=3 RESUME=latest bash "$D/run_skyrl.sh"
grep -iE "resum|global_step" "${WORK:-$HOME}/logs/${RUN}_3_latest.log" | head -5
