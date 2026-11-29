"""Rollout/trainer mismatch metrics for SkyRL runs (opt-in: V2_MISMATCH_METRICS=1).

These measure the *numerical* disagreement between the sampler (vLLM) and the trainer (FSDP) on the same weights:
`log r = old_log_probs - rollout_logprobs` per sampled token, where `old_log_probs` is the trainer's recompute of the
behaviour policy at experience prep. This is NOT the policy-vs-reference KL that the KL loss regularises
(`policy/policy_kl`, pi_theta vs pi_ref); see V2/cloud/numerics_acceptance.md.

Direction matches SkyRL 6279604 (`off_policy_correction_utils.compute_tis_ratio`): ratio r = pi_old / pi_rollout, and
token TIS multiplies the loss by min(r, token_tis_ratio_clip_high), detached.

Metrics (masked tokens only; padding never enters a statistic):
  mm/abs_logp_diff_mean   mean |log r|
  mm/k3_kl                mean of (r - 1) - log r: unbiased estimate of KL(pi_rollout || pi_trainer), because tokens
                          are sampled from pi_rollout
  mm/ratio_mean, mm/ratio_p01, mm/ratio_p50, mm/ratio_p99, mm/ratio_min, mm/ratio_max
  mm/tis_clip_frac        fraction of tokens with r > cap (the cap in use, or 2.0 "would-be" when TIS is off)
  mm/ess_token            normalised effective sample size of the token weights (sum w)^2 / (n sum w^2), w = TIS
                          weight if TIS is on, else r
  mm/ess_seq              same over per-sequence weights exp(sum_t log r), log-clipped at +-20 like SkyRL
  mm/seq_abs_logratio_mean  mean |sum_t log r| per sequence
  mm/tis_loss_rel_change  (TIS on) |sum m (L_tis - L)| / sum |m L|: how much TIS changed this batch's objective
  mm/tis_weight_abs_dev   (TIS on) mean |w - 1| over masked tokens
Reported per micro-batch through SkyRL's own `off_policy_metrics` dict; SkyRL averages them over micro-batches, so
quantiles are micro-batch averages, not exact global quantiles.
"""
from __future__ import annotations

import os

ENV_FLAG = "V2_MISMATCH_METRICS"
TARGETS = ("skyrl.backends.skyrl_train.utils.ppo_utils",
           "skyrl.backends.skyrl_train.utils.off_policy_correction_utils")
LOG_CLIP = 20.0
DEFAULT_CAP = 2.0


def mismatch_metrics(old_log_probs, rollout_logprobs, loss_mask, tis_cap: float | None = None,
                     tis_on: bool = False) -> dict[str, float]:
    import torch
    with torch.no_grad():
        m = loss_mask.to(torch.bool)
        n = int(m.sum().item())
        if n == 0:
            return {}
        lr = (old_log_probs.float() - rollout_logprobs.float()).clamp(-LOG_CLIP, LOG_CLIP)
        x = lr[m]
        r = x.exp()
        cap = float(tis_cap if tis_cap is not None else DEFAULT_CAP)
        w = r.clamp(max=cap) if tis_on else r
        q = torch.quantile(r, torch.tensor([0.01, 0.5, 0.99], dtype=r.dtype, device=r.device)) if n > 1 else r.repeat(3)
        seq_lr = (lr * m).sum(-1)
        has = m.any(-1)
        seq_lr = seq_lr[has]
        ws = seq_lr.clamp(-LOG_CLIP, LOG_CLIP).exp()
        ess = lambda v: float((v.sum() ** 2 / (v.numel() * (v ** 2).sum())).item()) if v.numel() else float("nan")  # noqa: E731
        return {
            "mm/abs_logp_diff_mean": float(x.abs().mean().item()),
            "mm/k3_kl": float(((r - 1) - x).mean().item()),
            "mm/ratio_mean": float(r.mean().item()),
            "mm/ratio_p01": float(q[0].item()), "mm/ratio_p50": float(q[1].item()), "mm/ratio_p99": float(q[2].item()),
            "mm/ratio_min": float(r.min().item()), "mm/ratio_max": float(r.max().item()),
            "mm/tis_clip_frac": float((r > cap).float().mean().item()),
            "mm/ess_token": ess(w),
            "mm/ess_seq": ess(ws),
            "mm/seq_abs_logratio_mean": float(seq_lr.abs().mean().item()) if seq_lr.numel() else float("nan"),
            "mm/n_tokens": float(n),
        }


def tis_distortion(loss, corrected_loss, loss_mask, old_log_probs, rollout_logprobs, cap) -> dict[str, float]:
    """How much token TIS changed this batch's objective: |sum m (L_tis - L)| / sum |m L|, and mean |w - 1|."""
    import torch
    with torch.no_grad():
        m = loss_mask.to(loss.dtype)
        denom = (loss * m).abs().sum().clamp(min=1e-12)
        w = (old_log_probs.float() - rollout_logprobs.float()).clamp(-LOG_CLIP, LOG_CLIP).exp().clamp(max=float(cap))
        mb = loss_mask.to(torch.bool)
        return {"mm/tis_loss_rel_change": float((((corrected_loss - loss) * m).sum().abs() / denom).item()),
                "mm/tis_weight_abs_dev": float((w[mb] - 1).abs().mean().item()) if mb.any() else 0.0}


def _wrap(orig):
    if getattr(orig, "_v2_mismatch", False):
        return orig

    def apply_off_policy_correction(loss, old_log_probs, rollout_logprobs, loss_mask, off_policy_correction, *a, **kw):
        out = orig(loss, old_log_probs, rollout_logprobs, loss_mask, off_policy_correction, *a, **kw)
        if rollout_logprobs is not None:
            try:
                tis_on = getattr(off_policy_correction, "tis_ratio_type", None) == "token"
                cap = getattr(off_policy_correction, "token_tis_ratio_clip_high", None)
                out[2].update(mismatch_metrics(old_log_probs, rollout_logprobs, loss_mask, cap, tis_on))
                if tis_on:
                    out[2].update(tis_distortion(loss, out[0], loss_mask, old_log_probs, rollout_logprobs, cap))
            except Exception as e:  # metrics must never break training
                out[2]["mm/error"] = 1.0
                print(f"[v2-mismatch-metrics] {type(e).__name__}: {e}", flush=True)
        return out
    apply_off_policy_correction._v2_mismatch = True
    apply_off_policy_correction.__wrapped__ = orig
    return apply_off_policy_correction


def patch(module) -> bool:
    """Wrap `apply_off_policy_correction` where `module` exposes it (ppo_utils imports it by name, so both modules
    must be patched for the loss functions to see the wrapper)."""
    fn = getattr(module, "apply_off_policy_correction", None)
    if fn is None or getattr(fn, "_v2_mismatch", False):
        return False
    module.apply_off_policy_correction = _wrap(fn)
    print(f"[v2-mismatch-metrics] patched {module.__name__} (pid {os.getpid()})", flush=True)
    return True


def install_import_hooks(targets=TARGETS) -> None:
    from V2.skyrl.import_hooks import on_import
    for t in targets:
        on_import(t, patch)
