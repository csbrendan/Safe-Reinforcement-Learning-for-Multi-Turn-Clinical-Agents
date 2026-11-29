"""Rollout/trainer mismatch metrics (V2/skyrl/mismatch_metrics.py) and the post-import hook (V2/skyrl/import_hooks.py).
CPU only. The TIS reference below copies SkyRL 6279604 `off_policy_correction_utils.compute_tis_ratio` (token branch)."""
from __future__ import annotations

import math
import sys
import types

import pytest

torch = pytest.importorskip("torch")

from V2.skyrl import mismatch_metrics as MM  # noqa: E402
from V2.skyrl.import_hooks import on_import  # noqa: E402


def skyrl_token_tis(old, rollout, cap):
    """SkyRL 6279604: ratio = exp(old - rollout) (log-clip 20), then torch.clamp(ratio, max=cap)."""
    r = torch.exp((old - rollout).clamp(-20, 20))
    return torch.clamp(r, max=cap)


def test_direction_matches_skyrl_ratio():
    old = torch.tensor([[-1.0, -2.0]])
    roll = torch.tensor([[-1.5, -1.0]])   # trainer more confident on token 0, less on token 1
    m = MM.mismatch_metrics(old, roll, torch.ones(1, 2))
    assert math.isclose(m["mm/ratio_max"], math.exp(0.5), rel_tol=1e-6)
    assert math.isclose(m["mm/ratio_min"], math.exp(-1.0), rel_tol=1e-6)
    assert torch.allclose(skyrl_token_tis(old, roll, 2.0), torch.tensor([[math.exp(0.5), math.exp(-1.0)]]))


def test_zero_mismatch():
    lp = torch.randn(3, 7)
    m = MM.mismatch_metrics(lp, lp.clone(), torch.ones(3, 7))
    assert m["mm/abs_logp_diff_mean"] == 0 and abs(m["mm/k3_kl"]) < 1e-7
    assert math.isclose(m["mm/ess_token"], 1.0) and math.isclose(m["mm/ess_seq"], 1.0)
    assert m["mm/tis_clip_frac"] == 0 and m["mm/ratio_p50"] == 1.0


def test_padding_never_enters_statistics():
    old = torch.tensor([[-1.0, -1.0, 99.0, -99.0]])
    roll = torch.tensor([[-1.1, -0.9, -5.0, 5.0]])
    mask = torch.tensor([[1, 1, 0, 0]])
    m = MM.mismatch_metrics(old, roll, mask)
    assert m["mm/n_tokens"] == 2 and math.isclose(m["mm/abs_logp_diff_mean"], 0.1, rel_tol=1e-5)
    assert m["mm/ratio_max"] < 1.2 and m["mm/ratio_min"] > 0.8


def test_k3_estimates_kl_rollout_to_trainer():
    """Tokens sampled from q (rollout); r = p/q with p the trainer. Mean k3 -> KL(q || p)."""
    g = torch.Generator().manual_seed(0)
    q = torch.tensor([0.5, 0.3, 0.15, 0.05])
    p = torch.tensor([0.45, 0.35, 0.12, 0.08])
    x = torch.multinomial(q, 200_000, replacement=True, generator=g)
    old, roll = p.log()[x].unsqueeze(0), q.log()[x].unsqueeze(0)
    m = MM.mismatch_metrics(old, roll, torch.ones_like(old))
    kl_qp = float((q * (q / p).log()).sum())
    assert abs(m["mm/k3_kl"] - kl_qp) < 0.1 * kl_qp + 1e-4
    assert m["mm/k3_kl"] >= 0


def test_tis_clip_fraction_and_ess():
    old = torch.tensor([[math.log(3.0), 0.0, 0.0, 0.0]])
    roll = torch.zeros(1, 4)                 # ratios 3, 1, 1, 1
    off = MM.mismatch_metrics(old, roll, torch.ones(1, 4), tis_cap=2.0, tis_on=False)
    on = MM.mismatch_metrics(old, roll, torch.ones(1, 4), tis_cap=2.0, tis_on=True)
    assert off["mm/tis_clip_frac"] == 0.25 == on["mm/tis_clip_frac"]
    assert math.isclose(off["mm/ess_token"], 36 / (4 * 12), rel_tol=1e-6)   # w = 3,1,1,1
    assert math.isclose(on["mm/ess_token"], 25 / (4 * 7), rel_tol=1e-6)     # w = 2,1,1,1 after the cap
    assert on["mm/ess_token"] > off["mm/ess_token"]


def test_sequence_ess_one_dominant_sequence():
    old = torch.tensor([[5.0, 5.0], [0.0, 0.0], [0.0, 0.0]])
    m = MM.mismatch_metrics(old, torch.zeros(3, 2), torch.ones(3, 2))
    assert m["mm/ess_seq"] < 0.4          # ~1/3: one sequence carries nearly all weight


def _fake_ppo_module():
    def apply_off_policy_correction(loss, old_log_probs, rollout_logprobs, loss_mask, off_policy_correction):
        return loss * 1.0, loss_mask, {"is_ratio_mean": 1.0}
    return types.SimpleNamespace(__name__="fake_ppo_utils", apply_off_policy_correction=apply_off_policy_correction)


def test_wrapper_adds_metrics_without_changing_loss_or_mask():
    mod = _fake_ppo_module()
    assert MM.patch(mod) is True and MM.patch(mod) is False          # idempotent
    loss, mask = torch.ones(2, 3), torch.ones(2, 3)
    cfg = types.SimpleNamespace(tis_ratio_type="token", token_tis_ratio_clip_high=2.0)
    out_loss, out_mask, metrics = mod.apply_off_policy_correction(loss, torch.zeros(2, 3), torch.zeros(2, 3), mask, cfg)
    assert torch.equal(out_loss, loss) and out_mask is mask
    assert metrics["is_ratio_mean"] == 1.0 and metrics["mm/abs_logp_diff_mean"] == 0.0
    _, _, m2 = mod.apply_off_policy_correction(loss, torch.zeros(2, 3), None, mask, cfg)   # no rollout logprobs
    assert not any(k.startswith("mm/") for k in m2)


def test_wrapper_never_breaks_training_on_metric_error():
    mod = _fake_ppo_module()
    MM.patch(mod)
    out = mod.apply_off_policy_correction(torch.ones(1, 2), torch.zeros(1, 2), torch.zeros(1, 3), torch.ones(1, 2),
                                          types.SimpleNamespace(tis_ratio_type=None))   # shape mismatch
    assert out[2].get("mm/error") == 1.0


def test_post_import_hook(tmp_path, monkeypatch):
    (tmp_path / "v2hookpkg").mkdir()
    (tmp_path / "v2hookpkg" / "__init__.py").write_text("")
    (tmp_path / "v2hookpkg" / "target.py").write_text("def apply_off_policy_correction(l, o, r, m, c):\n"
                                                      "    return l, m, {}\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    seen = []
    on_import("v2hookpkg.target", lambda mod: seen.append(MM.patch(mod)))
    import v2hookpkg.target as t  # noqa: E402
    assert seen == [True] and getattr(t.apply_off_policy_correction, "_v2_mismatch", False)
    sys.modules.pop("v2hookpkg.target", None)


def test_tis_distortion_metrics_through_wrapper():
    def apply_off_policy_correction(loss, old, roll, mask, cfg):   # behaves like SkyRL with token TIS on
        return loss * skyrl_token_tis(old, roll, cfg.token_tis_ratio_clip_high), mask, {}
    mod = types.SimpleNamespace(__name__="fake_tis", apply_off_policy_correction=apply_off_policy_correction)
    MM.patch(mod)
    cfg = types.SimpleNamespace(tis_ratio_type="token", token_tis_ratio_clip_high=2.0)
    loss, mask = torch.ones(1, 4), torch.ones(1, 4)
    old = torch.tensor([[math.log(3.0), 0.0, 0.0, 0.0]])            # weights after cap: 2, 1, 1, 1
    _, _, m = mod.apply_off_policy_correction(loss, old, torch.zeros(1, 4), mask, cfg)
    assert math.isclose(m["mm/tis_loss_rel_change"], 1 / 4, rel_tol=1e-6)
    assert math.isclose(m["mm/tis_weight_abs_dev"], 1 / 4, rel_tol=1e-6)
    _, _, m0 = mod.apply_off_policy_correction(loss, torch.zeros(1, 4), torch.zeros(1, 4), mask, cfg)
    assert m0["mm/tis_loss_rel_change"] == 0 and m0["mm/tis_weight_abs_dev"] == 0
