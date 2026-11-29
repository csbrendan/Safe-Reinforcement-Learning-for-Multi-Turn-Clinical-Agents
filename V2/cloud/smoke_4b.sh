#!/usr/bin/env bash
# GPU smoke on a rented node: MedGemma 4B LoRA GRPO, SkyRL + vLLM, SD-Bench's 5 public synthetic cases, arm C,
# Qwen3-8B aux on the last GPU (V2/cloud/serve_aux.sh must be up). Plumbing only; not a result.
#   Phase 1: 2 steps, checkpoint every step to $CKPT (s3://... or local)
#   Phase 2: same command with 3 steps and resume_mode=latest; must log "resuming from global_step 2" and run 1 step
# Usage:  source ~/.secrets/cloud_s3.env; CKPT=s3://<bucket>/v2/smoke_4b bash V2/cloud/smoke_4b.sh
set -euo pipefail
WORK="${WORK:-$HOME}"; REPO="$WORK/rl-gains-in-clinical-tasks"; PY="$WORK/SkyRL/.venv/bin/python"; M="$WORK/models"
CKPT="${CKPT:-$WORK/ckpts/v2_smoke_4b}"
NG=$(nvidia-smi -L | wc -l); NT=$(( NG - 1 ))           # training GPUs; the last one serves aux models
(( NT >= 1 )) || { echo "need >= 2 GPUs (1 aux + >= 1 train)" >&2; exit 1; }
export CUDA_VISIBLE_DEVICES=$(seq -s, 0 $(( NT - 1 )))
cd "$REPO"; export PYTHONPATH="$REPO"
curl -sf localhost:8101/v1/models >/dev/null && curl -sf localhost:8100/v1/models >/dev/null || { echo "aux servers down" >&2; exit 1; }
CFG="$WORK/cloud_smoke_synthetic.json"; sed "s#MODELS/#$M/#g" V2/sdbench_configs/cloud_smoke_synthetic.json > "$CFG"
export V2_ENV_CONFIG="$CFG"
DATA="$WORK/data/synthetic_train.jsonl"; mkdir -p "$(dirname "$DATA")"
"$PY" -m tasks.v2_sdbench.skyrl_env build-data --env-config "$CFG" --out "$DATA"

run() {  # $1 = max_training_steps, $2 = resume_mode
  "$PY" -m V2.skyrl.main_sdbench \
    data.train_data="['$DATA']" data.val_data="['$DATA']" environment.env_class=sdbench \
    trainer.algorithm.advantage_estimator=grpo trainer.algorithm.use_kl_loss=false \
    trainer.policy.model.path="$M/medgemma4b_text" \
    trainer.policy.model.lora.rank=32 trainer.policy.model.lora.alpha=64 trainer.policy.optimizer_config.lr=1.0e-5 \
    trainer.strategy=fsdp trainer.placement.colocate_all=true \
    trainer.placement.policy_num_gpus_per_node=$NT trainer.placement.ref_num_gpus_per_node=$NT \
    generator.inference_engine.backend=vllm generator.inference_engine.num_engines=$NT \
    generator.inference_engine.tensor_parallel_size=1 generator.inference_engine.run_engines_locally=true \
    generator.inference_engine.gpu_memory_utilization=0.6 generator.batched=false \
    generator.use_conversation_multi_turn=true generator.max_turns=25 generator.max_input_length=16000 \
    generator.n_samples_per_prompt=8 generator.sampling_params.temperature=1.25 \
    generator.sampling_params.max_generate_length=400 \
    generator.sampling_params.additional_kwargs="{stop_token_ids: [1, 106]}" \
    trainer.max_prompt_length=1024 trainer.train_batch_size=4 trainer.policy_mini_batch_size=4 \
    trainer.micro_forward_batch_size_per_gpu=1 trainer.micro_train_batch_size_per_gpu=1 \
    trainer.update_epochs_per_batch=1 trainer.epochs=10 trainer.max_training_steps="$1" \
    trainer.eval_before_train=false trainer.eval_interval=-1 \
    trainer.ckpt_interval=1 trainer.max_ckpts_to_keep=2 trainer.resume_mode="$2" trainer.ckpt_path="$CKPT" \
    trainer.logger=console trainer.project_name=v2_cloud_smoke trainer.run_name=smoke_4b \
    trainer.log_path="$WORK/logs/skyrl"
}
mkdir -p "$WORK/logs"
echo "== phase 1: 2 steps, fresh";  run 2 none   2>&1 | tee "$WORK/logs/smoke_p1.log"
echo "== phase 2: resume to 3";     run 3 latest 2>&1 | tee "$WORK/logs/smoke_p2.log"
grep -iE "resum|global_step" "$WORK/logs/smoke_p2.log" | head -5
"$PY" -c "import sys,skyrl.backends.skyrl_train.utils.io.io as io; p=sys.argv[1]+'/latest_ckpt_global_step.txt'; print('latest ckpt step:', io.open_file(p,'r').read().strip())" "$CKPT"
echo "smoke done: check reward/KL/frac_reward_zero_std in smoke_p1.log, and that phase 2 resumed at step 2"
