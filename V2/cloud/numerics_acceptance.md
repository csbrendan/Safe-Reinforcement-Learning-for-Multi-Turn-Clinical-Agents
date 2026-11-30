# Numerical acceptance criteria for V2 RL runs (proposed 2026-11-29)

**Stack, frozen:** SkyRL `6279604` with FSDP2, vLLM 0.33, colocated (see `runpod_stack.md`). No migration.
**Status:** proposed. Thresholds marked *(provisional)* are recalibrated after the first runs with the new metrics.

## 1. Two different KLs: never conflate them

| | **Rollout/trainer mismatch KL** | **Policy/reference KL** |
|---|---|---|
| What | KL(π_rollout ‖ π_trainer) **on the same weights**: vLLM vs FSDP numerics | KL(π_θ ‖ π_ref): how far training moved the policy from the base |
| Cause | Kernel, fusion and reduction-order differences (bf16 non-associativity) | Learning (intended), regularised by the KL loss |
| Logged as | `policy/loss_metrics/mm/k3_kl` (ours); `policy/minibatch_rollout_logprobs_abs_diff_*` (SkyRL) | `policy/policy_kl` (SkyRL, k3; scaled by `kl_loss_coef` in the loss) |
| Should be | ≈ 0 and **flat** over training | > 0 and growing slowly; part of the method |
| Remedy if high | Fix the numerics (kernel/backend), then token TIS | Method choice (coefficient); not a bug |
| 2026-11-29 values (27B) | mean \|Δ log p\| 0.030–0.046 (k3 not yet logged) | 0.003–0.006 at `kl_loss_coef` 0.001 |

## 2. Mismatch metrics (`V2/skyrl/mismatch_metrics.py`, on by default in `run_skyrl.sh`)

- **Inputs:** per sampled token, `log r = old_log_probs − rollout_logprobs`, with **r = π_old / π_rollout**. That is
  SkyRL's ratio direction: `compute_tis_ratio` in `off_policy_correction_utils.py` at `6279604`. Masked tokens only.
- **Metrics:**
  - `mm/abs_logp_diff_mean`;
  - `mm/k3_kl` = mean[(r − 1) − log r], unbiased for KL(π_rollout ‖ π_trainer);
  - `mm/ratio_{mean,p01,p50,p99,min,max}`;
  - `mm/tis_clip_frac`;
  - `mm/ess_token`, `mm/ess_seq`;
  - with TIS on: `mm/tis_loss_rel_change` and `mm/tis_weight_abs_dev`.
- **Why we compute our own:** SkyRL's built-in `is_ratio_{std,min,max}` multiply by the mask before reducing, so
  padding zeros enter them; `is_ratio_min` is 0 whenever there is padding. Don't use those three.

## 3. Acceptance criteria (per run; evaluated on the mean over steps, plus worst step)

| Metric | Accept | Investigate | Stop the run |
|---|---|---|---|
| `mm/abs_logp_diff_mean` | ≤ 0.05 | 0.05–0.08 | > 0.08, or rising over steps |
| `mm/k3_kl` *(provisional)* | ≤ 0.005 | 0.005–0.01 | > 0.01 |
| `mm/ratio_p01` / `mm/ratio_p99` | ≥ 0.7 / ≤ 1.5 | outside | p99 > 3 |
| `mm/tis_clip_frac` (cap 2.0) | ≤ 0.5% | 0.5–2% | > 2% |
| `mm/ess_token` | ≥ 0.95 | 0.90–0.95 | < 0.90 |
| `mm/ess_seq` | diagnostic only (see note) | | |
| TIS on: `mm/tis_loss_rel_change` | ≤ 0.02 | 0.02–0.05 | > 0.05 |
| TIS on: `mm/tis_weight_abs_dev` | ≤ 0.05 | 0.05–0.10 | > 0.10 |

**On sequence ESS:** with a per-token gap around 0.03–0.05 over ~600 assistant tokens, the summed log-ratio per
episode has a spread of order 1 nat, so sequence-level weights are badly spread (expected ESS ≈ 0.2–0.4).
Sequence-level IS is impractical for our episode lengths. **Use token-level TIS**; track `mm/ess_seq` only as a
diagnostic.

The `mm/k3_kl` thresholds are tighter than Fireworks' public "< 0.01 is production-grade" figure. That figure is a
model-level k3 measured under their own protocol, so it isn't directly comparable. Recalibrate once we have measured
values.

## 4. Correction policy

1. **Fix the numerics first.** *(4B deprioritized 2026-11-29: the 4B gap of 0.16 and its FA2/Triton test are
   parked until Brendan asks.)* For 27B, `validation_session_27b.sh` N1 checks the default backend against §3.
2. **Token TIS as a guard:** `TIS=token TIS_CAP=2.0`, i.e. `off_policy_correction.tis_ratio_type=token`,
   `token_tis_ratio_clip_high=2.0`. Turn it on only once N1 (`validation_session_27b.sh`) shows it doesn't materially distort 27B updates:
   - both TIS distortion metrics in the "accept" band;
   - and paired TIS-on vs TIS-off runs agree within run-to-run noise on `policy/policy_kl`, `policy/grad_norm`,
     `policy/policy_entropy` and reward over the first steps.
3. **Identical settings across comparable arms.** At a given model size, arms A/B/C share the TIS on/off setting,
   `TIS_CAP`, the vLLM attention backend and FA version, `POLICY_LOSS` (SkyRL default `dppo`, now set explicitly),
   `KL_COEF` and the context caps. Different settings between 4B and 27B are allowed but must be reported.
   `run_skyrl.sh` writes all of them into the `<RUN>.timing` line.
4. **Report** in methods: backend, FA version, TIS setting, and the per-run mismatch metrics, mean and worst step.

## 4b. Direct weight-sync verification (added 2026-11-29)

A flat mismatch is necessary but not sufficient evidence that vLLM serves the trainer's weights. `SYNC_CHECK=1`
(`V2/skyrl/sync_check.py`) checks the sync path directly:
- it hashes the tensors the trainer hands to `save_file` against the written adapter file, at every sync;
- it snapshots every synced adapter;
- it dumps each step's batch.

`diagnostics/sync_replay.py` then re-scores step k's recorded rollout tokens in a fresh vLLM loaded with each snapshot.
The rollout log-probs must match snapshot k−1, within the decode-vs-prefill floor measured at step 1, and be closer to
it than to k−2 or the initial adapter. A high-LR canary run makes adjacent snapshots separable.
`diagnostics/integrity_check.py` covers key sets, finiteness and per-sync deltas, Adam/scheduler/RNG state in
checkpoints, and byte-exact restored weights after resume. Pass criteria: `V2/agentclinic_27b_rl_plan.md` §3.

## 5. IsoExec and bitwise parity: monitor, don't migrate

- **IsoExec today:** a separate fork (`zanderjiang/SkyRL-IsoExec`) on the Megatron backend, demonstrated on
  MiMo/GLM/Qwen3.5, with no Gemma 3 and no LoRA stated, at about 25% step overhead. Not in SkyRL main as of
  2026-11-29: main had 22 commits past our pin, none for IsoExec or batch invariance.
- **Re-evaluate only if all hold:** it lands in SkyRL main *and* supports FSDP2 plus LoRA plus Gemma 3 *and* our
  mismatch metrics fail the "accept" band after the backend fix and TIS.
- **Check:** `git -C <SkyRL clone> log origin/main --oneline -i --grep='isoexec\|batch.invariant\|bitwise'`, monthly
  or before each training campaign.
