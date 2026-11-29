#!/usr/bin/env bash
# One SkyRL LoRA-GRPO run on a rented node, on SD-Bench's 5 public synthetic cases (arm C), Qwen3-8B aux on the LAST
# GPU (V2/cloud/serve_aux.sh). Feasibility runs only (plumbing, throughput, memory, resume) — never a result.
# Env knobs (defaults = 4B smoke):
#   MODEL=$WORK/models/medgemma4b_text  NT=<train GPUs, default all but last>  TP=1 (vLLM tensor parallel per engine)
#   STEPS=2  RESUME=none|latest  CKPT=$WORK/ckpts/<RUN>  RUN=smoke_4b  BATCH=4  NSAMP=8  CKPT_INT=1  GPU_UTIL=0.6
# Logs: $WORK/logs/<RUN>_<STEPS>_<RESUME>.log, plus $WORK/logs/<RUN>.timing (wall clock per invocation).
set -euo pipefail
WORK="${WORK:-$HOME}"; REPO="$WORK/rl-gains-in-clinical-tasks"; PY="$WORK/SkyRL/.venv/bin/python"; M="$WORK/models"
MODEL="${MODEL:-$M/medgemma4b_text}"; RUN="${RUN:-smoke_4b}"; STEPS="${STEPS:-2}"; RESUME="${RESUME:-none}"
CKPT="${CKPT:-$WORK/ckpts/$RUN}"; TP="${TP:-1}"; BATCH="${BATCH:-4}"; NSAMP="${NSAMP:-8}"; CKPT_INT="${CKPT_INT:-1}"
GPU_UTIL="${GPU_UTIL:-0.6}"
NG=$(nvidia-smi -L | wc -l); NT="${NT:-$(( NG - 1 ))}"
(( NT >= 1 && NT < NG )) || { echo "NT must be 1..$(( NG - 1 )) (last GPU is aux)" >&2; exit 1; }
(( NT % TP == 0 )) || { echo "NT=$NT not divisible by TP=$TP" >&2; exit 1; }
export CUDA_VISIBLE_DEVICES=$(seq -s, 0 $(( NT - 1 )))
cd "$REPO"; export PYTHONPATH="$REPO" HF_HOME="$WORK/hf" V2_SDBENCH_DIR="$WORK/v2_bench/sdbench" AGENTCLINIC_DIR="$WORK/v2_bench/AgentClinic"
curl -sf localhost:8101/v1/models >/dev/null && curl -sf localhost:8100/v1/models >/dev/null || { echo "aux servers down" >&2; exit 1; }
mkdir -p "$WORK/logs" "$WORK/data"
CFG="$WORK/cloud_${RUN}.json"
sed -e "s#MODELS/#$M/#g" V2/sdbench_configs/cloud_smoke_synthetic.json \
  | "$PY" -c "import json,sys; c=json.load(sys.stdin); c['skyrl']={'tokenizer':sys.argv[1]}; json.dump(c,sys.stdout,indent=1)" "$MODEL" > "$CFG"
export V2_ENV_CONFIG="$CFG"
DATA="$WORK/data/synthetic_train.jsonl"
[[ -s "$DATA" ]] || "$PY" -m tasks.v2_sdbench.skyrl_env build-data --env-config "$CFG" --out "$DATA"
LOG="$WORK/logs/${RUN}_${STEPS}_${RESUME}.log"
t0=$(date +%s)
set +e
"$PY" -m V2.skyrl.main_sdbench \
  data.train_data="['$DATA']" data.val_data="['$DATA']" environment.env_class=sdbench \
  trainer.algorithm.advantage_estimator=grpo trainer.algorithm.use_kl_loss=false \
  trainer.policy.model.path="$MODEL" \
  trainer.policy.model.lora.rank=32 trainer.policy.model.lora.alpha=64 trainer.policy.optimizer_config.lr=1.0e-5 \
  trainer.strategy=fsdp trainer.placement.colocate_all=true \
  trainer.placement.policy_num_gpus_per_node=$NT trainer.placement.ref_num_gpus_per_node=$NT \
  generator.inference_engine.backend=vllm generator.inference_engine.num_engines=$(( NT / TP )) \
  generator.inference_engine.tensor_parallel_size=$TP generator.inference_engine.run_engines_locally=true \
  generator.inference_engine.gpu_memory_utilization=$GPU_UTIL generator.batched=false \
  generator.use_conversation_multi_turn=true generator.max_turns=25 generator.max_input_length=16000 \
  generator.n_samples_per_prompt=$NSAMP generator.sampling_params.temperature=1.25 \
  generator.sampling_params.max_generate_length=400 \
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
echo "$(date -Is) run=$RUN steps=$STEPS resume=$RESUME nt=$NT tp=$TP rc=$rc wall_s=$(( $(date +%s) - t0 ))" | tee -a "$WORK/logs/$RUN.timing"
[[ -f "$CKPT/latest_ckpt_global_step.txt" ]] && echo "latest ckpt step: $(cat "$CKPT/latest_ckpt_global_step.txt")"
du -sh "$CKPT" 2>/dev/null || true
exit $rc
