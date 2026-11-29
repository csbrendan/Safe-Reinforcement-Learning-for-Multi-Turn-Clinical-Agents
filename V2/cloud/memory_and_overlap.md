# 27B memory headroom and rollout/training overlap: options (2026-11-29)

**Status:** design note. Nothing here has been run.

**Measured baseline (`feasibility_2026-11-29.md`):** colocated SkyRL on 4× H100 80 GB.
- **Placement:** policy FSDP over GPUs 0–2, plus one vLLM engine per GPU (TP=1, sleep mode); Qwen3-8B env on GPU 3.
- **Peak memory:** **77.4 / 80 GiB** with KL (reference model loaded); **75.5 GiB** without.
- **Step time (48 episodes):** generate 30–43 s, reference forward ~9 s, train 26–29 s, sync 5–7 s, plus a checkpoint
  of ~60 s every N steps.
- **Utilisation:** the env GPU is at 97% while it is busy.

## A. Memory headroom

| Option | Saves | Cost / risk | Experimental implication |
|---|---|---|---|
| A1. Adapter-only checkpoints (`ADAPTER_ONLY_CKPT=1`, implemented 2026-11-29) | Disk/time, not GPU memory | Needs FSDP2 GPU validation | None (same state restored) |
| A2. Reference log-probs from the **policy with the LoRA adapter disabled**, not a separate reference model | Most of the reference model's footprint (~2.3 GiB extra peak today) and its load time | Needs a SkyRL change (reference = base, which holds exactly for LoRA from the base). One extra forward without the adapter | **None**: same KL target. Recommended way to keep KL cheaply |
| A3. Lower vLLM `gpu_memory_utilization` (0.90 → ~0.85) with `max_model_len` 4096–6144 | KV cache headroom | Longer contexts are refused or truncated. AgentClinic episodes are ≤ 2.9K tokens today; SD-Bench may be longer | Must not truncate real episodes: check the max lengths per benchmark first |
| A4. FSDP2 `cpu_offload=true` (params + optimizer to CPU) | Large | Slower train step (PCIe traffic); 2 TB host RAM is plenty | None |
| A5. Smaller micro-batches / fewer tokens per micro-step | Activations | More steps per update | None if the global batch is fixed |
| A6. 8× H100/H200 node: 4–6 training GPUs, TP=2 engines, env on its own GPU(s) | Everything | ~2× $/hr | None |

**KL decision:** do not remove KL to save memory without a decision on the method.
- V1's GRPO used KL (β 0.02 in `grpo_disagg`). The V2 SD-Bench arm configs were written with **no KL**. That needs
  reconciling *as a method choice*: KL constrains how far the policy drifts toward shortcut procedures, which is
  exactly the behaviour the thesis studies.
- **Recommendation:** keep KL as a pre-registered constant across arms. Implement A2 so it costs almost no memory.

## B. Rollout/training overlap (throughput)

Today, generation (~35 s) and training (~45 s, including the reference pass) are **serial**, because the same GPUs
alternate under `colocate_all`.

| Option | SkyRL support (`6279604`) | Requirement | Experimental implication |
|---|---|---|---|
| B1. One-step off-policy pipelining (`docs/.../one_step_off_async.mdx`) | Yes (FSDP) | **Colocation off**: inference and training on separate GPUs | Rollouts lag the policy by one step. Needs off-policy correction (SkyRL `off_policy_correction`, e.g. token TIS). Same setting across arms |
| B2. Fully async (`fully_async.mdx`, `max_staleness_steps`) | Yes | Separate GPUs | Larger staleness. Same as above, stronger |
| B3. Faster env model | Ours | More vLLM batch (`max_num_seqs`, batched tokens) on GPU 3, or a second env GPU | None if the env model and decoding stay identical |
| B4. Fewer checkpoints | Ours | `CKPT_INT` 10–20 (adapter-only makes it cheap) | Recovery granularity |

**At 27B on one 4-GPU node, B1/B2 aren't practical.** One FSDP training GPU can't hold 27B plus optimizer comfortably,
and the env needs a GPU. So B1 implies an **8-GPU node**, e.g. 4 training GPUs (FSDP), 2 inference GPUs (one TP=2
engine) and 1–2 env GPUs.
- **Expected gain:** step time drops from ~80 s to roughly max(generate, train) ≈ 35–45 s, about 2×, at about 2× the
  $/hr. The cost per step is therefore roughly flat, while the wall-clock time halves.

**Recommendation:**
- Stay synchronous and colocated on 4× H100 for the next pilots: on-policy, simplest, and matched to V1's GRPO.
- Do B3 and B4 now.
- Re-evaluate B1 only if the wall-clock time for the full experiment matrix becomes the constraint, and then
  pre-register the off-policy correction.

## C. Rollout/trainer log-prob agreement (correctness)

27B: 0.03–0.05 mean |Δ log p|, at the bf16 floor. Further reduction options, none needed yet:
- SkyRL off-policy correction (token TIS / mask IS) as a guard;
- batch-invariant kernels or unified execution (IsoExec), which aren't in the pinned commit.

Track `policy/minibatch_rollout_logprobs_abs_diff_mean` every run. Stop if it exceeds ~0.08 at 27B.
