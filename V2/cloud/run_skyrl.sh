#!/usr/bin/env bash
# One SkyRL LoRA-GRPO feasibility run on a rented node. Never a result: adapters are disposable.
#   ENV=agentclinic (default): AgentClinic-MedQA VALIDATION cases only, doctor = policy, Qwen3-8B patient/measurement/
#                              moderator on the LAST GPU (V2/cloud/serve_aux.sh). No external APIs.
#   ENV=sdbench:               SD-Bench's 5 public synthetic cases (plumbing only; SD-Bench work is on hold).
# Knobs: MODEL  NT (train GPUs, default all but last)  TP (vLLM TP per engine)  STEPS  RESUME=none|latest  RUN
#        CKPT  BATCH (cases/step)  NSAMP (rollouts/case)  CKPT_INT  GPU_UTIL  KL_COEF (0 = no KL, no ref model)
#        SKY / M (staged local copies, see stage_local.sh)  MAX_GEN (tokens per doctor turn)
#        ADAPTER_ONLY_CKPT=1 (LoRA-only ckpt)  MISMATCH_METRICS=1|0 (default 1)  TIS=none|token TIS_CAP=2.0
#        POLICY_LOSS=dppo (SkyRL default; set explicitly)  VLLM_FA_VERSION=2 | VLLM_ATTN_BACKEND=TRITON_ATTN
#        SYNC_CHECK=1 (direct weight-sync check: adapter snapshot per sync + per-step batch dump; V2/skyrl/sync_check.py)
#        SEED (trainer.seed, default 42 = SkyRL default)  LR (default 1.0e-5; raise ONLY for the sync canary)
# Writes $WORK/logs/<RUN>_<STEPS>_<RESUME>.log, .gpu.csv (nvidia-smi every 5 s) and appends <RUN>.timing.
set -euo pipefail
WORK="${WORK:-$HOME}"; REPO="$WORK/rl-gains-in-clinical-tasks"; SKY="${SKY:-$WORK/SkyRL}"; PY="$SKY/.venv/bin/python"
export PATH="$SKY/.venv/bin:$PATH"   # ninja etc. for vLLM/FlashInfer JIT kernels (TP>1 all-reduce)
M="${M:-$WORK/models}"; ENV="${ENV:-agentclinic}"
MODEL="${MODEL:-$M/medgemma4b_text}"; RUN="${RUN:-smoke_4b}"; STEPS="${STEPS:-2}"; RESUME="${RESUME:-none}"
CKPT="${CKPT:-$WORK/ckpts/$RUN}"; TP="${TP:-1}"; BATCH="${BATCH:-4}"; NSAMP="${NSAMP:-8}"; CKPT_INT="${CKPT_INT:-1}"
GPU_UTIL="${GPU_UTIL:-0.6}"; KL_COEF="${KL_COEF:-0}"; MAX_INPUT="${MAX_INPUT:-16000}"; MAX_MODEL_LEN="${MAX_MODEL_LEN:-}"
NG=$(nvidia-smi -L | wc -l); NT="${NT:-$(( NG - 1 ))}"
(( NT >= 1 && NT < NG )) || { echo "NT must be 1..$(( NG - 1 )) (last GPU is aux)" >&2; exit 1; }
(( NT % TP == 0 )) || { echo "NT=$NT not divisible by TP=$TP" >&2; exit 1; }
# SkyRL drops whole prompts until BATCH*NSAMP divides the data-parallel size (trainer._remove_tail_data); with
# BATCH=2 NSAMP=4 on 3 GPUs that leaves ZERO prompts and an empty-batch crash. Refuse uneven configs up front.
(( (BATCH * NSAMP) % NT == 0 )) || { echo "BATCH*NSAMP=$(( BATCH * NSAMP )) not divisible by NT=$NT (SkyRL would drop prompts)" >&2; exit 1; }
export CUDA_VISIBLE_DEVICES=$(seq -s, 0 $(( NT - 1 )))
cd "$REPO"; export PYTHONPATH="$REPO" HF_HOME="$WORK/hf" V2_SDBENCH_DIR="$WORK/v2_bench/sdbench" \
  AGENTCLINIC_DIR="$WORK/v2_bench/AgentClinic"
# Opt-in V2 patches, installed in every Ray worker via V2/skyrl/site/sitecustomize.py:
#   ADAPTER_ONLY_CKPT=1  LoRA-only checkpoints (V2/skyrl/adapter_ckpt.py); validate on FSDP2 GPUs first
#   MISMATCH_METRICS=1   rollout/trainer mismatch metrics mm/* (V2/skyrl/mismatch_metrics.py); default ON (cheap)
MISMATCH_METRICS="${MISMATCH_METRICS:-1}"
#   SYNC_CHECK=1         snapshot every synced LoRA adapter + hash check (V2/skyrl/sync_check.py) and dump each step's
#                        training batch (rollout tokens + log-probs) for V2/cloud/diagnostics/sync_replay.py
SYNC_CHECK="${SYNC_CHECK:-0}"; SEED="${SEED:-42}"; LR="${LR:-1.0e-5}"; SYNC_KW=""
if [[ "${ADAPTER_ONLY_CKPT:-0}" == 1 || "$MISMATCH_METRICS" == 1 || "$SYNC_CHECK" == 1 ]]; then
  export PYTHONPATH="$REPO/V2/skyrl/site:$PYTHONPATH"
  if [[ "$SYNC_CHECK" == 1 ]]; then
    export V2_SYNC_CHECK=1 V2_SYNC_SNAPSHOT_DIR="$WORK/sync/${RUN}_${RESUME}"; rm -rf "$V2_SYNC_SNAPSHOT_DIR" "$WORK/export/${RUN}_${RESUME}"
    SYNC_KW="trainer.dump_data_batch=true trainer.export_path=$WORK/export/${RUN}_${RESUME}"
    echo "sync check ON: snapshots $V2_SYNC_SNAPSHOT_DIR, batch dumps $WORK/export/${RUN}_${RESUME}/dumped_data"
  fi
  [[ "${ADAPTER_ONLY_CKPT:-0}" == 1 ]] && export V2_ADAPTER_ONLY_CKPT=1 && echo "adapter-only checkpoints ON"
  [[ "$MISMATCH_METRICS" == 1 ]] && export V2_MISMATCH_METRICS=1 && echo "mismatch metrics ON (policy/loss_metrics/mm/*)"
fi
# vLLM attention kernel for rollouts (4B log-prob gap test). vLLM 0.33 has NO env vars for this (checked
# vllm/envs.py at v0.33.0); it reads engine args: attention_config.flash_attn_version (2|3|4; default 3 on Hopper
# per vllm/v1/attention/backends/fa_utils.py) and attention_backend (e.g. TRITON_ATTN). Passed via engine_init_kwargs.
ATTN_KW=""
[[ -n "${VLLM_FA_VERSION:-}" ]] && ATTN_KW="$ATTN_KW generator.inference_engine.engine_init_kwargs.attention_config.flash_attn_version=$VLLM_FA_VERSION"
[[ -n "${VLLM_ATTN_BACKEND:-}" ]] && ATTN_KW="$ATTN_KW generator.inference_engine.engine_init_kwargs.attention_backend=$VLLM_ATTN_BACKEND"
curl -sf localhost:8101/v1/models >/dev/null || { echo "aux server (Qwen3-8B :8101) down" >&2; exit 1; }
mkdir -p "$WORK/logs" "$WORK/data"

if [[ "$ENV" == agentclinic ]]; then
  CFG="$WORK/cloud_ac_${RUN}.json"
  printf '{"env_url": "http://127.0.0.1:8101/v1", "env_model": "local-aux", "env_family": "qwen", "max_infs": 20,
 "rollout_log": "%s"}\n' "$WORK/logs/${RUN}_rollouts.jsonl" > "$CFG"
  export V2_AC_CONFIG="$CFG"
  DATA="$WORK/data/ac_validation.jsonl"
  [[ -s "$DATA" ]] || "$PY" -m tasks.v2_agentclinic.skyrl_env build-data --out "$DATA"
  ENTRY=V2.skyrl.main_agentclinic; MAX_TURNS=20; MAX_GEN="${MAX_GEN:-200}"   # upstream: 20 doctor turns, 200 tokens
else
  curl -sf localhost:8100/v1/models >/dev/null || { echo "reader server (:8100) down" >&2; exit 1; }
  CFG="$WORK/cloud_${RUN}.json"
  sed -e "s#MODELS/#$M/#g" V2/sdbench_configs/cloud_smoke_synthetic.json \
    | "$PY" -c "import json,sys; c=json.load(sys.stdin); c['skyrl']={'tokenizer':sys.argv[1]}; json.dump(c,sys.stdout,indent=1)" "$MODEL" > "$CFG"
  export V2_ENV_CONFIG="$CFG"
  DATA="$WORK/data/synthetic_train.jsonl"
  [[ -s "$DATA" ]] || "$PY" -m tasks.v2_sdbench.skyrl_env build-data --env-config "$CFG" --out "$DATA"
  ENTRY=V2.skyrl.main_sdbench; MAX_TURNS=25; MAX_GEN="${MAX_GEN:-400}"
fi
# vLLM context cap (KV-cache budget): 27B at GPU_UTIL 0.8 had only 6.3 GiB KV, below one 16K sequence (8.76 GiB).
ENGINE_LEN=""; [[ -n "$MAX_MODEL_LEN" ]] && ENGINE_LEN="generator.inference_engine.engine_init_kwargs.max_model_len=$MAX_MODEL_LEN"
(( ${MAX_MODEL_LEN:-999999} > MAX_INPUT )) || { echo "MAX_MODEL_LEN must exceed MAX_INPUT" >&2; exit 1; }
# Token-level truncated importance sampling (SkyRL off_policy_correction): ratio = exp(old_logp - rollout_logp),
# loss *= min(ratio, TIS_CAP). Use identical settings across comparable arms (V2/cloud/numerics_acceptance.md).
TIS="${TIS:-none}"; TIS_CAP="${TIS_CAP:-2.0}"; POLICY_LOSS="${POLICY_LOSS:-dppo}"
case "$TIS" in
  none)  OPC="" ;;
  token) OPC="trainer.algorithm.off_policy_correction.tis_ratio_type=token trainer.algorithm.off_policy_correction.token_tis_ratio_clip_high=$TIS_CAP" ;;
  *) echo "TIS must be none or token" >&2; exit 1 ;;
esac
if [[ "$KL_COEF" == 0 ]]; then KL="trainer.algorithm.use_kl_loss=false"
else KL="trainer.algorithm.use_kl_loss=true trainer.algorithm.kl_loss_coef=$KL_COEF"; fi

LOG="$WORK/logs/${RUN}_${STEPS}_${RESUME}.log"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw --format=csv,noheader -l 5 \
  > "${LOG%.log}.gpu.csv" & SMI=$!
trap 'kill $SMI 2>/dev/null || true' EXIT
t0=$(date +%s)
set +e
"$PY" -m "$ENTRY" \
  data.train_data="['$DATA']" data.val_data="['$DATA']" environment.env_class="$ENV" \
  trainer.algorithm.advantage_estimator=grpo trainer.algorithm.policy_loss_type=$POLICY_LOSS $KL $OPC $ENGINE_LEN $ATTN_KW $SYNC_KW trainer.seed=$SEED \
  trainer.policy.model.path="$MODEL" \
  trainer.policy.model.lora.rank=32 trainer.policy.model.lora.alpha=64 trainer.policy.optimizer_config.lr=$LR \
  trainer.strategy=fsdp trainer.placement.colocate_all=true \
  trainer.placement.policy_num_gpus_per_node=$NT trainer.placement.ref_num_gpus_per_node=$NT \
  generator.inference_engine.backend=vllm generator.inference_engine.num_engines=$(( NT / TP )) \
  generator.inference_engine.tensor_parallel_size=$TP generator.inference_engine.run_engines_locally=true \
  generator.inference_engine.gpu_memory_utilization=$GPU_UTIL generator.batched=false \
  generator.use_conversation_multi_turn=true generator.max_turns=$MAX_TURNS generator.max_input_length=$MAX_INPUT \
  generator.n_samples_per_prompt=$NSAMP generator.sampling_params.temperature=1.0 \
  generator.sampling_params.max_generate_length=$MAX_GEN \
  generator.sampling_params.additional_kwargs="{stop_token_ids: [1, 106]}" \
  trainer.max_prompt_length=1024 trainer.train_batch_size=$BATCH trainer.policy_mini_batch_size=$BATCH \
  trainer.micro_forward_batch_size_per_gpu=1 trainer.micro_train_batch_size_per_gpu=1 \
  trainer.update_epochs_per_batch=1 trainer.epochs=100 trainer.max_training_steps="$STEPS" \
  trainer.eval_before_train=false trainer.eval_interval=-1 \
  trainer.ckpt_interval=$CKPT_INT trainer.max_ckpts_to_keep=2 trainer.resume_mode="$RESUME" trainer.ckpt_path="$CKPT" \
  trainer.logger=console trainer.project_name=v2_cloud trainer.run_name="$RUN" \
  trainer.log_path="$WORK/logs/skyrl" "${@}" > "$LOG" 2>&1
rc=$?
set -e
echo "$(date -Is) run=$RUN env=$ENV model=$(basename "$MODEL") steps=$STEPS resume=$RESUME nt=$NT tp=$TP kl=$KL_COEF tis=$TIS:$TIS_CAP loss=$POLICY_LOSS fa=${VLLM_FA_VERSION:-default} attn=${VLLM_ATTN_BACKEND:-default} seed=$SEED lr=$LR sync_check=$SYNC_CHECK rc=$rc wall_s=$(( $(date +%s) - t0 ))" \
  | tee -a "$WORK/logs/$RUN.timing"
[[ -f "$CKPT/latest_ckpt_global_step.txt" ]] && echo "latest ckpt step: $(cat "$CKPT/latest_ckpt_global_step.txt")"
du -sh "$CKPT" 2>/dev/null || true
exit $rc
