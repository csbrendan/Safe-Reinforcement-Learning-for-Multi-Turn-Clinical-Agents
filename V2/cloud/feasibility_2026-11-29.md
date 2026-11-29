# RunPod feasibility log, 2026-11-29

**Question:** can RunPod reliably and economically run V2's multi-turn GRPO with MedGemma 27B?

**Setup:**
- RunPod Secure Cloud: 4× H100 80 GB SXM with NVLink, EUR-IS-1 (Iceland), $17.59/hr, 500 GB network volume at
  `/workspace`.
- SkyRL `6279604` with torch 2.14 / CUDA 13, vLLM 0.33, Ray 2.57. Host driver 595.
- Data: AgentClinic-MedQA **validation cases only**; the 138 test cases stay sealed. Adapters are disposable.
- Env roles (patient, measurement agent, moderator): self-hosted Qwen3-8B on GPU 3. No external APIs.
- **Budget:** $250 total for pod time, counted from 10:16 PST.

## Milestone 1: 4B multi-turn GRPO smoke + checkpoint recovery — PASSED (11:34 PST)

`ENV=agentclinic RUN=ac_smoke_4b BATCH=3 NSAMP=4 bash V2/cloud/smoke_4b.sh`, LoRA r32/α64, lr 1e-5, no KL. Phase 1
ran 2 fresh steps with a checkpoint after each. Phase 2 resumed with `resume_mode=latest` and ran step 3.

| Check | Result |
|---|---|
| Rollout generation | 36 multi-turn episodes, 10–20 s each on the pod (vs ~15 min per episode on Spark 2) |
| Reward computation | Strict moderator reward. Mean 0.17, 0.50 and 0.58 over steps 1–3; nonzero variance within groups (e.g. case 13: 1, 0, 1, 0) |
| Gradient update | grad norm 0.13–0.21, policy loss 0.018–0.048, clip ratio 0.008–0.03 |
| Weight sync (colocated, LoRA) | 2.0–3.1 s per step |
| Checkpoint save | 12–25 s per step to `/workspace`. Phase 2 logged "Resuming from global_step: 2" and the latest step is 3. `max_ckpts_to_keep=2` pruned step 1 |
| Step time (12 episodes) | 32–56 s: generate ~12 s, policy train 4–15 s, sync 3–4 s, checkpoint 12–25 s |
| Throughput | 350–1,550 tokens/s per GPU (trainer) |
| Peak memory | GPUs 0–2: 49 GiB (vLLM at 0.6 utilisation plus FSDP). GPU 3 (aux): 64 GiB |
| Launch overhead | ~7 min per launch from local disk (476 s for 2 steps). Each restart pays it again |

**Issues found and fixed** (none are specific to RunPod):
1. **Network volume.** It reads at 177 MB/s; local disk does 4–10 GB/s. The first launch from `/workspace` took
   more than 15 min to load weights. Fix: `V2/cloud/stage_local.sh` copies the SkyRL env (~7 min) and the models
   (4B: 70 s) to local disk each session.
2. **Silent batch trimming.** SkyRL drops whole prompts until BATCH×NSAMP divides the data-parallel size. With
   BATCH=2, NSAMP=4 on 3 GPUs that left zero prompts and an empty-batch crash. `run_skyrl.sh` now refuses uneven
   configs.
3. **Gemma chat template.** SkyRL tokenises observations as user-after-user, which Gemma's template rejects. Fix:
   `V2/skyrl/patch_gemma_template.py` writes a training-only template, on the staged copy only, without the
   alternation guard. It is verified to render alternating conversations byte-identically.

**Open issues:**
- **Rollout/trainer log-prob mismatch.** The mean absolute gap between vLLM's log-probs and the trainer's is
  **0.16 nats** (max 6.8). FlashAttention 2.8.3 is installed and in use. Diagnose before any real experiment, since
  it biases the importance ratios. Leads: bf16 numerics, Gemma 3 sliding window (episodes are 1.1–1.8K tokens,
  window 1,024), sampling at temperature 1.
  - **Probe at 12:58 PST:** vLLM scored four real 1.7–2.2K-token 4B rollout transcripts token by token; Hugging Face
    then rescored the same token IDs (`lp_probe.py`). Mean absolute gap: **0.040 / 0.038 / 0.042** for FA2 / SDPA /
    eager below position 1,024, and **0.029 / 0.029 / 0.030** above it.
    - Sliding window and attention implementation are **ruled out**. Pure prefill numerics sit at the normal bf16
      floor (~0.03–0.04).
    - The training gap (0.16) is 4–5× that floor. SkyRL's EOS appending is ruled out: it only applies to stop strings,
      and we use stop token IDs, which vLLM keeps in the output.
    - **Next suspects:** vLLM's decode path versus the trainer's single forward pass (batched decode kernels, CUDA
      graphs, LoRA kernels), and outlier tokens (max 6.8). Next test: per-token diffs, e.g. the first token of each
      turn. Mitigation if it persists: truncated importance sampling.
  - **Formatting note, not a mismatch:** SkyRL stitches turns as `<end_of_turn><start_of_turn>user` without the
    template's newline. Both sides see the same IDs, so it doesn't cause a mismatch, but it is a small deviation
    from Gemma's template.
- **Checkpoints save the full model.** A 4B checkpoint is about 9.5 GB: 3 × 3.0 GB FSDP model shards, 0.45 GB of
  optimizer state and a 1 MB LoRA adapter. Projected 27B: ~55–60 GB per checkpoint, so 2 kept checkpoints use
  ~120 GB of the 500 GB volume, and saving takes minutes. Look for a LoRA-only save option before the real runs.
- **Metrics scrapers.** SkyRL's Ray GPU and vLLM metrics scrapers fail in the pod (`-1` metrics port). GPU
  utilisation and memory come from our own `nvidia-smi` sampling (`<run>.gpu.csv`) instead.

**Cost so far:** about $25 (10:16–11:36 PST).

## Milestone 2: 27B inference smoke — PASSED (12:57 PST)

- **Weights:** downloaded straight to local disk in 27 s (51 GB). eos is `[1, 106]`.
- **Server:** vLLM TP=2 on GPUs 0–1 came up in 151 s once `ninja` was on PATH. The first launch failed because
  FlashInfer JIT-compiles an all-reduce kernel for TP>1.
- **Episodes:** 22 prompting-only episodes, frozen chat protocol, Qwen3-8B env, 15–28 s each, 0 errors. The full
  50-case baseline was paused here; it resumes from these 22.
- **Preliminary results** (first 22 validation cases by id, not a random sample):
  - 15 / 22 correct;
  - 18 / 22 autonomous commits;
  - tests used in 22 / 22 (mean 4.4);
  - mean 10.6 questions;
  - 0 role violations.

## Milestone 3: 27B multi-turn GRPO training smoke — PASSED (13:19 PST)

**Run:** `RUN=ac_smoke_27b MODEL=medgemma-27b-text-it NT=3 TP=1 BATCH=3 NSAMP=4 STEPS=2 GPU_UTIL=0.90
MAX_MODEL_LEN=8192 MAX_INPUT=7800 CKPT_INT=1`, LoRA r32/α64, no KL.
- Training GPUs 0–2 each hold one vLLM engine (full 51 GB weights, sleeping during training) and an FSDP shard.
- Qwen3-8B env runs on GPU 3.

| Check | Result |
|---|---|
| Rollout generation | 24 multi-turn episodes; 28–31 s per step of 12 episodes |
| Reward | Mean 0.50 at step 1. Within-group variance in 4 of 6 cases; cases 13 and 110 were 4/4 correct (zero advantage) |
| Gradient update | grad norm 0.26; `train_critic_and_policy` 8.5–30.9 s |
| Weight sync | 6.3–8.7 s (transfer 4.6–5.5 s) |
| Checkpoint | **56 GB** per step (full model shards); 54–67 s to save to `/workspace` |
| Peak memory | **75.1–75.5 GiB** of 80 per training GPU; 43 GiB on GPU 3 |
| **Rollout/trainer log-prob gap** | **0.030–0.032 mean (max 0.9–1.3): the bf16 floor**. The 0.16 gap is specific to 4B |
| Wall time | 853 s for 2 steps, including about 7 min of start-up |

**Failed first launch:** at `GPU_UTIL=0.80` with a 16K context, vLLM had 6.3 GiB of KV cache against 8.76 GiB needed
for one sequence. Fixed by capping context at 8K (our episodes are at most about 6.5K tokens) and raising
`GPU_UTIL` to 0.90.

## (superseded) Milestone 2 blocker: HF token (11:36 PST)

Resolved 12:38 PST: the token was on Spark 2; it was sent over SSH stdin and is kept at `/root/.secrets` (600).

The pod has no Hugging Face token for the gated `google/medgemma-27b-text-it`. Brendan stores one with
`WORK=/workspace bash V2/cloud/hf_token.sh store` (hidden prompt). Pushing Spark 2's local copy (54 GB) isn't viable
over its Wi-Fi uplink; bulk SSH transfers dropped repeatedly today.

**Plan once the token is stored:**
1. Download to `/workspace` (~10 min) and stage to local disk (~5 min, plus the template patch).
2. Prompting-only 27B baseline on the 50 validation cases (chat protocol).
3. 27B GRPO smoke: `NT=3 TP=1`, one vLLM engine per training GPU (54 GB weights each, sleep mode while training),
   FSDP over 3 GPUs, `engine_init_kwargs.max_model_len=16384`.
4. Short pilot, then checkpoint recovery.
