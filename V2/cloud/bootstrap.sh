#!/usr/bin/env bash
# Runs ON a fresh rented GPU node (root VM or container). Idempotent. Trains nothing.
# Builds SkyRL's own env at the pinned commit (the one tasks/v2_sdbench/skyrl_env.py was written against),
# clones this repo + AgentClinic, downloads MedGemma 4B text + Qwen3-8B, checks GPUs, runs CPU tests.
#
# Needs an HF read-only token (MedGemma is gated): HF_TOKEN in the env, or /root/.secrets/hf_token (see hf_token.sh)
# Optional, for checkpoints to S3-compatible storage: source ~/.secrets/cloud_s3.env (see V2/cloud/README.md)
set -euo pipefail
SKYRL_COMMIT="${SKYRL_COMMIT:-6279604}"
REPO_URL="${REPO_URL:-https://github.com/csbrendan/Safe-Reinforcement-Learning-for-Multi-Turn-Clinical-Agents.git}"
WORK="${WORK:-$HOME}"                       # point at the persistent volume (e.g. /workspace) on container hosts
REPO="$WORK/rl-gains-in-clinical-tasks"; SKY="$WORK/SkyRL"; MODELS="$WORK/models"
# keep every cache on the persistent volume (RunPod: the container disk is wiped when the pod stops)
export HF_HOME="${HF_HOME:-$WORK/hf}" UV_CACHE_DIR="${UV_CACHE_DIR:-$WORK/.uv-cache}" RAY_TMPDIR="${RAY_TMPDIR:-/tmp/ray}"
if [[ $EUID -eq 0 ]] && ! command -v rsync >/dev/null || ! command -v tmux >/dev/null; then
  [[ $EUID -eq 0 ]] && apt-get update -qq && apt-get install -y -qq rsync tmux git curl >/dev/null || true
fi
# HF token: an already-exported HF_TOKEN is used as is; otherwise it's read from $WORK/.secrets/hf_token
# (/root/.secrets/hf_token by default; stored with `bash V2/cloud/hf_token.sh store`). Never echoed or logged.
[[ -n "${HF_TOKEN:-}" ]] || source "$(dirname "$0")/hf_token.sh" load
: "${HF_TOKEN:?no HF token: run bash V2/cloud/hf_token.sh store (hidden prompt) first}"

echo "== GPUs, driver, shm, disk"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
nvidia-smi topo -m | head -8 || true
drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
(( drv >= 580 )) || { echo "driver $drv < 580: SkyRL's torch 2.14 / CUDA 13 wheels need >= 580" >&2; exit 1; }
df -h /dev/shm "$WORK" | tail -n +1
shm_gb=$(df -BG --output=size /dev/shm | tail -1 | tr -dc 0-9); (( shm_gb >= 32 )) || echo "WARNING: /dev/shm ${shm_gb}G; Ray/vLLM want >= 32G"

echo "== uv"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/0.9.4/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

echo "== SkyRL @ $SKYRL_COMMIT (torch 2.14, vLLM 0.33, Ray 2.57 from its uv.lock)"
[[ -d "$SKY/.git" ]] || git clone -q https://github.com/NovaSky-AI/SkyRL.git "$SKY"
git -C "$SKY" fetch -q origin && git -C "$SKY" checkout -q "$SKYRL_COMMIT"
(cd "$SKY" && uv sync --extra fsdp)
PY="$SKY/.venv/bin/python"
"$PY" -c "import s3fs" 2>/dev/null || uv pip install --python "$PY" -q s3fs
uv pip install --python "$PY" -q pytest

echo "== repo + AgentClinic (public, MIT) + SD-Bench (public)"
[[ -d "$REPO/.git" ]] || git clone -q "$REPO_URL" "$REPO"
git -C "$REPO" pull -q --ff-only
mkdir -p "$WORK/v2_bench"
[[ -d "$WORK/v2_bench/AgentClinic" ]] || git clone -q https://github.com/SamuelSchmidgall/AgentClinic.git "$WORK/v2_bench/AgentClinic"
git -C "$WORK/v2_bench/AgentClinic" checkout -q b6fbe22
# SD-Bench: the public repo (microsoft/sdbench @ 304ce96) ships the synthetic cases; mimic/ and nejm/ hold READMEs only.
SDB="$WORK/v2_bench/sdbench"
[[ -d "$SDB/.git" ]] || git clone -q https://github.com/microsoft/sdbench.git "$SDB"
git -C "$SDB" checkout -q 304ce96
restricted=$(find "$SDB/data/processed_case_data/mimic" "$SDB/data/processed_case_data/nejm" -type f ! -name README.md 2>/dev/null | head -3)
if [[ -n "$restricted" ]]; then
  echo "REFUSING: MIMIC/NEJM case files on this node (no PhysioNet/NEJM data on cloud boxes): $restricted" >&2; exit 1
fi

echo "== weights"
"$PY" - "$MODELS" <<'PYEOF'
import sys; from huggingface_hub import snapshot_download
d = sys.argv[1]
for rid, name in [("google/medgemma-4b-it", "medgemma-4b-it"), ("Qwen/Qwen3-8B", "qwen3-8b")]:
    print(rid, "->", snapshot_download(rid, local_dir=f"{d}/{name}"))
PYEOF
# Text-only MedGemma 4B (drop the vision tower), same as Spark's medgemma4b_text; eos [1, 106]
[[ -d "$MODELS/medgemma4b_text" ]] || (cd "$REPO" && PYTHONPATH="$REPO" "$PY" -m framework.infra.prep_text_base \
    --src "$MODELS/medgemma-4b-it" --out "$MODELS/medgemma4b_text")
# v2stop: same weights, generation_config eos [1, 106] (<end_of_turn> stops), = Spark's medgemma4b_text_v2stop
"$PY" - "$MODELS/medgemma4b_text" <<'PYEOF'
import json, sys; p = sys.argv[1] + "/generation_config.json"; g = json.load(open(p))
g["eos_token_id"] = [1, 106]; json.dump(g, open(p, "w"), indent=2); print("eos", g["eos_token_id"])
PYEOF

echo "== CPU tests in the SkyRL env (report only)"
(cd "$REPO" && PYTHONPATH="$REPO" V2_SDBENCH_DIR="$WORK/v2_bench/sdbench" AGENTCLINIC_DIR="$WORK/v2_bench/AgentClinic" "$PY" -m pytest -q -p no:cacheprovider \
   tests/test_v2_sdbench*.py tests/test_v2_agentclinic.py | tail -5) || echo "WARNING: CPU test failures above"

echo "== GPU import check"
(cd "$REPO" && PYTHONPATH="$REPO" "$PY" - <<'PYEOF'
import torch, vllm, ray, skyrl_gym
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpus", torch.cuda.device_count(), torch.cuda.get_device_name(0))
print("vllm", vllm.__version__, "ray", ray.__version__)
from tasks.v2_sdbench.skyrl_env import SDBenchEnv
print("SDBenchEnv base:", SDBenchEnv.__mro__[1].__module__)
PYEOF
)
echo "bootstrap OK. Next: V2/cloud/serve_aux.sh, then V2/cloud/smoke_4b.sh (needs Brendan's go-ahead)"
