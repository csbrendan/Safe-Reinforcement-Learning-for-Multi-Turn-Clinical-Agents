# RunPod feasibility: 27B multi-turn GRPO on AgentClinic (2026-11-29)

**Question:** can RunPod reliably and economically run V2's multi-turn GRPO with MedGemma 27B?

**Answer: yes, at small batch, with three engineering caveats** (§5):
- checkpoints save the full model;
- memory headroom is about 3 GiB;
- each launch carries about 7 minutes of fixed start-up.

Today's RL adapters are feasibility artifacts only. They were trained on AgentClinic **validation** cases; the 138
test cases stayed sealed.

## Setup

- **Pod:** RunPod Secure Cloud, 4× H100 80 GB SXM with NVLink, EUR-IS-1 (Iceland), $17.59/hr, plus a 500 GB network
  volume ($35/month).
- **Stack:** SkyRL `6279604` (torch 2.14 / CUDA 13, vLLM 0.33, Ray 2.57); host driver 595.
- **Placement:** GPUs 0–2 train. Each holds one vLLM engine, which sleeps during training, plus one FSDP shard.
  GPU 3 runs Qwen3-8B as patient, measurement agent and moderator. No external APIs.
- **Code:**
  - env: `tasks/v2_agentclinic/skyrl_env.py`;
  - runner: `V2/cloud/run_skyrl.sh`;
  - session staging: `V2/cloud/stage_local.sh`;
  - template patch: `V2/skyrl/patch_gemma_template.py`.
- **Artifacts:** `V2/agentclinic_runs/artifacts/2026-11-29/runpod/`. Raw logs, which contain container IDs and paths,
  are kept on Spark 2 only, in `results/v2_cloud/runpod_20261129/`.

## 1. Milestones

| # | Milestone | Result |
|---|---|---|
| 1 | 4B multi-turn GRPO smoke + resume | **Passed** (11:34 PST) |
| 2 | 27B inference smoke | **Passed** (12:57). vLLM TP=2 server, frozen eval protocol, 0 errors |
| 3 | **27B multi-turn GRPO smoke** (2 steps × 12 episodes) | **Passed** (13:19) |
| 4 | **27B pilot**: 12 steps × 48 episodes, KL on, checkpoint every 4 | **Passed** (14:03) |
| 5 | **Crash recovery**: SIGKILL mid-step 6, then `resume_mode=latest` | **Passed**: "Resuming from global_step: 4", steps 5–12 completed |
| 6 | 27B prompting-only baseline, all 50 validation cases | **Done** (14:06); see `V2/agentclinic_runs/baseline_comparison.md` |

## 2. 27B pilot measurements

**Config:** BATCH=6 cases × NSAMP=8 rollouts (48 episodes per step); LoRA r32/α64; lr 1e-5; KL loss coefficient
0.001 with a reference model; `GPU_UTIL=0.90`; context cap 8,192. Per-step data:
`artifacts/2026-11-29/runpod/pilot27b_steps.csv`.

| Metric | Steady state (steps 2–12) | Notes |
|---|---|---|
| Step time | **74–95 s**; **~139 s on checkpoint steps** | The first step after each launch is ~95 s (train warm-up 45 s) |
| Generate 48 multi-turn episodes | 30–43 s | ~1,250–1,450 tokens per episode (max 2,887) |
| Reference-model forward (KL) | 8.6–10 s | Only needed with KL on |
| Policy train (FSDP over 3 GPUs) | 26–29 s | |
| Weight sync (LoRA, colocated) | 5.0–7.3 s | |
| Checkpoint save | ~60 s per save, **56 GB** each | Full model shards plus optimizer plus adapter (§5.1) |
| Trainer throughput | **850–970 tokens/s per GPU** | 510–550 on warm-up steps |
| Reward (strict moderator) | 0.44–0.77, no trend | Not expected to improve in 12 steps; pass@8 mostly 1.0 |
| KL to the reference | **0.003–0.006** | Moving, as it should |
| Gradient norm | **0.06–0.17** | No spikes |
| Clip ratio | 0.0001–0.0012 | |
| Entropy | 0.52–0.57, stable | |
| **Rollout/trainer log-prob gap** | **0.032–0.046 mean** (max 1.7–5.8) | At the bf16 floor (§4) |
| Peak GPU memory | **77.0–77.4 GiB of 80** (GPUs 0–2); 43.4 GiB (GPU 3) | 75 GiB without KL / the reference model |
| GPU utilisation | Training GPUs 61–68% while busy (33–35% overall, including start-up); **GPU 3 (env) 97% while busy** | The env model saturates during generation |

**Crash recovery:**
- Hard kill (SIGKILL plus `ray stop --force`) at 21:38:03 UTC, during step 6.
- The latest checkpoint was step 4, so step 5's work was lost, as expected.
- The relaunch with the same command and `RESUME=latest` logged "Resuming from global_step: 4", redid step 5 with new
  rollouts and finished step 12.
- Recovery overhead: one relaunch (~7 min start-up) plus the lost partial work since the last checkpoint.

## 3. Cost: actual vs projected

| Item | Actual |
|---|---|
| Pod time 10:16–14:07 PST (all of today's work after the $250 cap was set) | 3.85 h × $17.59 ≈ **$68** |
| Pod time since launch (09:22 PST, including idle and bootstrap) | ~4.75 h ≈ **$84** |
| Network volume | $35/month while it exists (holds ~131 GB of disposable checkpoints) |
| Pilot only (two launches, 12 steps plus crash) | 2,569 s wall ≈ $12.6 |

**Projection for 100 training steps at this batch** (48 episodes per step, KL on, checkpoint every 10):
- 100 × ~85 s, plus 10 × ~60 s of checkpointing, plus ~7 min start-up ≈ **2.6 h ≈ $46**.
- Without KL: about $40.
- With adapter-only checkpoints: about $37.

This matches the earlier $45–50 estimate made from the smoke test.

## 4. Log-prob agreement (correctness)

| Setting | Mean abs gap | Source |
|---|---|---|
| 27B training (SkyRL, pod) | **0.030–0.046** | Smoke + pilot |
| 4B training (SkyRL, pod) | **0.16** (max 6.8) | 4B smoke |
| 4B, vLLM 0.33 prefill vs HF (FA2 / SDPA / eager), real transcripts, pod | 0.029–0.042 | `lp_probe.py` |
| 4B, vLLM 0.20 **decode** (temp 1) vs HF SDPA, Spark 2 | 0.023 (first token of turn 0.046) | `lp_decode.py`, offline |

**Ruled out for the 4B gap:**
- Gemma 3 sliding window: no position effect across the 1,024-token boundary.
- Attention implementation: FA2 = SDPA = eager.
- SkyRL EOS appending: stop *token* IDs are kept by vLLM.
- The 4B checkpoint's 64 extra vocabulary rows (262,208 vs 262,144): zero probability mass.
- vLLM backend selection: FLASH_ATTN for both 4B and 27B.

**Remaining candidates**, both of which need the pod's exact stack:
- vLLM 0.33's decode kernels at head_dim 256 (4B), against 128 (27B);
- the trainer's handling of the re-saved 4B text checkpoint: tied embeddings under FSDP plus LoRA, and the
  transformers-5 config format.

**Further offline tests (Spark 2, after the pod work, no pod time):**
- **vLLM LoRA path:** a zero-initialised r32 / α64 all-linear adapter attached in vLLM 0.20 decode, rescored by HF:
  0.0229 mean, the same as without LoRA. Ruled out on vLLM 0.20.
- **VLM branch:** both checkpoints are `gemma3_text` / `Gemma3ForCausalLM` with no `vision_config`, so SkyRL's
  `check_is_vlm` is False for both. Ruled out.

**Leading hypothesis (untested):**
- On H100 (sm_90), vLLM 0.33's FLASH_ATTN backend uses **FlashAttention-3** Hopper kernels. The 4B has
  **head_dim 256**; the 27B has 128 and sits at the floor.
- Spark's GB10 can't run FA3, which would explain why every offline reproduction sits at the floor.

**Next test** (~10 min, next time a pod is up):
1. The 4B smoke with `VLLM_FLASH_ATTN_VERSION=2`, then `VLLM_ATTENTION_BACKEND=TRITON_ATTN`.
2. If the gap drops to ~0.03, it's the FA3 head-dim-256 decode path. Then use FA2/Triton for 4B rollouts, or rely on
   off-policy correction.
3. If it doesn't drop, dump per-token rollout and trainer log-probs, which points to the trainer side.

27B, the target model, is not affected.

**Formatting note:** SkyRL stitches turns as `<end_of_turn><start_of_turn>user` without the template's newline.
Both sides see the same IDs, so this is not a mismatch, but it is a deviation from Gemma's template.

## 5. Bottlenecks and recommendations

1. **Adapter-only checkpointing** (largest saving). SkyRL's FSDP save (`fsdp_strategy.save_checkpoint`) writes
   `save_model.state_dict()`, which is the base model plus LoRA: 56 GB and ~60 s per save at 27B. Proposed patch:
   - Save only `requires_grad` (LoRA) tensors plus optimizer, scheduler and RNG state.
   - On resume, build the base model from `model.path` and load the adapter and optimizer non-strictly.
   - Expected size: ~1 GB per checkpoint (r32 adapter ≈ 0.2–0.3 GB, plus fp32 Adam moments).
   - This makes checkpointing every few steps cheap, and S3 off-site copies practical.
   - Validate with the same SIGKILL test.
2. **Memory headroom** is ~3 GiB per training GPU with KL on (77.4 / 80). Options:
   - (a) no KL / no reference model, matching the planned arms (75 GiB);
   - (b) a lower `GPU_UTIL` with a smaller context cap (episodes are ≤ 2.9K tokens; 8K is generous);
   - (c) TP=2 engines on 4 training GPUs, with the env model on a 5th GPU or on CPU-offloaded Qwen. That needs an
     8-GPU node;
   - (d) FSDP CPU offload of optimizer state.
   - Larger batches or 27B full-length SD-Bench contexts will need (c) or an 8× H100/H200 node.
3. **Throughput:**
   - **Env model:** GPU 3 is at 97% during generation. Raise vLLM's `max_num_seqs` and batched tokens, or give the
     env model a second GPU on an 8-GPU node.
   - **Generation and training are serial** (colocated). Async/off-policy SkyRL modes or a disaggregated rollout
     node would overlap them.
   - **Start-up:**
     - stage the SkyRL env and weights to local NVMe once per pod session (done: ~8 min);
     - keep long-running jobs in one launch;
     - the ~7 min Ray/vLLM start-up is paid per launch, not per step.
   - **Checkpoint interval:** every 10–20 steps until adapter-only saves exist.
4. **Network volume** reads at 177 MB/s and **ignores chmod**. Use it for checkpoints and logs only; keep secrets
   and the hot env on local disk.
5. **Region:** EUR-IS-1 is fine for open data. MIMIC work later needs a US region and a PhysioNet DUA review of
   third-party GPU hosts.

## 6. Issues hit today and fixed (all generic, none RunPod-specific)

- **Python start-up from the network volume.** Fix: `stage_local.sh`.
- **Silent batch trimming.** SkyRL drops prompts until BATCH×NSAMP divides the DP size. Fix: the runner now refuses.
- **Gemma chat template.** It rejected SkyRL's user-after-user observation tokenisation. Fix: training-only
  template, verified byte-identical on alternating conversations.
- **`ninja` not on PATH.** FlashInfer's JIT needs it for TP>1. Fix: the scripts export the venv's `bin`.
- **27B KV cache.** Only 6.3 GiB at `GPU_UTIL` 0.8 with a 16K context. Fix: 8K cap and `GPU_UTIL` 0.9.
- **HF token.** Found on Spark 2 and sent over SSH stdin. It lives only on pod-local disk (600), because RunPod's
  `/workspace` ignores chmod. **Rotate it**: it is write-scoped.
