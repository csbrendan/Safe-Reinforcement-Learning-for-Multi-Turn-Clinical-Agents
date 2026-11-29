#!/usr/bin/env bash
# Copy the SkyRL env and model weights from the network volume ($WORK, ~177 MB/s on RunPod EUR-IS-1, slow for Python's
# many small imports) to the pod's local container disk ($LOCAL, 4-10 GB/s). Re-run after every pod (re)start:
# the container disk is wiped on stop. Checkpoints, logs and rollout logs stay on $WORK (persistent).
#   WORK=/workspace LOCAL=/root/local bash V2/cloud/stage_local.sh [model_dir ...]     (default: all of $WORK/models)
set -euo pipefail
WORK="${WORK:-/workspace}"; LOCAL="${LOCAL:-/root/local}"; SKYRL_COMMIT="${SKYRL_COMMIT:-6279604}"
export PATH="$HOME/.local/bin:$PATH" UV_CACHE_DIR="$WORK/.uv-cache" UV_LINK_MODE=copy
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/0.9.4/install.sh | sh
mkdir -p "$LOCAL/models"
t0=$(date +%s)
if [[ ! -x "$LOCAL/SkyRL/.venv/bin/python" ]]; then
  rsync -a --exclude .venv "$WORK/SkyRL/" "$LOCAL/SkyRL/"
  git -C "$LOCAL/SkyRL" checkout -q "$SKYRL_COMMIT"
  (cd "$LOCAL/SkyRL" && uv sync -q --extra fsdp)
  "$LOCAL/SkyRL/.venv/bin/python" -c "import s3fs" 2>/dev/null || uv pip install -q --python "$LOCAL/SkyRL/.venv/bin/python" s3fs
  uv pip install -q --python "$LOCAL/SkyRL/.venv/bin/python" pytest
fi
echo "venv staged in $(( $(date +%s) - t0 ))s"
models=("$@"); [[ ${#models[@]} -gt 0 ]] || models=($(ls "$WORK/models"))
for m in "${models[@]}"; do
  t1=$(date +%s); rsync -a "$WORK/models/$m/" "$LOCAL/models/$m/"; echo "model $m staged in $(( $(date +%s) - t1 ))s"
  # Gemma: training-only chat template without the role-alternation guard (V2/skyrl/patch_gemma_template.py)
  if [[ "$m" == medgemma* ]]; then
    (cd "$WORK/rl-gains-in-clinical-tasks" && "$LOCAL/SkyRL/.venv/bin/python" V2/skyrl/patch_gemma_template.py "$LOCAL/models/$m")
  fi
done
df -h "$LOCAL" | tail -1
echo "Use: SKY=$LOCAL/SkyRL M=$LOCAL/models with run_skyrl.sh / serve_aux.sh"
