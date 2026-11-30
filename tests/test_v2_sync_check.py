"""Direct weight-sync check (V2/skyrl/sync_check.py) and integrity checks (V2/cloud/diagnostics/integrity_check.py).
CPU only; a fake FSDP worker stands in for SkyRL's `_save_lora_adapters_and_sync`."""
from __future__ import annotations

import asyncio
import json
import os
import sys
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
from safetensors.torch import save_file  # noqa: E402

from V2.skyrl import sync_check as SC  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "V2", "cloud", "diagnostics"))
import integrity_check as IC  # noqa: E402


def _fake_module(tensors_by_call, corrupt: bool = False):
    calls = {"n": 0}

    class FSDPPolicyWorkerBase:
        async def _save_lora_adapters_and_sync(self, peft_model, lora_sync_path, client, lora_name="skyrl-lora"):
            import safetensors.torch as st
            t = tensors_by_call[calls["n"]]
            calls["n"] += 1
            os.makedirs(lora_sync_path, exist_ok=True)
            st.save_file(t, os.path.join(lora_sync_path, "adapter_model.safetensors"))   # looked up at call time
            if corrupt:   # simulate a file that differs from what the trainer handed over
                bad = {k: v + 1 for k, v in t.items()}
                save_file(bad, os.path.join(lora_sync_path, "adapter_model.safetensors"))
            with open(os.path.join(lora_sync_path, "adapter_config.json"), "w") as f:
                json.dump({"r": 2}, f)
            return "ok"
    return types.SimpleNamespace(__name__="fake_fsdp_worker", FSDPPolicyWorkerBase=FSDPPolicyWorkerBase)


def _adapters(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    out, a = [], torch.randn(2, 8, generator=g).to(torch.bfloat16)
    b = torch.zeros(8, 2, dtype=torch.bfloat16)
    for i in range(n):
        out.append({"base_model.model.layers.0.q_proj.lora_A.weight": a.clone(),
                    "base_model.model.layers.0.q_proj.lora_B.weight": b.clone()})
        b = b + 0.01 * (i + 1)
    return out


def test_sync_snapshots_and_manifest(tmp_path, monkeypatch):
    monkeypatch.setenv(SC.DIR_ENV, str(tmp_path / "snap"))
    mod = _fake_module(_adapters(3))
    assert SC.patch(mod) and not SC.patch(mod)
    w = mod.FSDPPolicyWorkerBase()
    for _ in range(3):
        assert asyncio.run(w._save_lora_adapters_and_sync(None, str(tmp_path / "sync"), None)) == "ok"
    rows = [json.loads(l) for l in open(tmp_path / "snap" / "manifest.jsonl")]
    assert [r["sync"] for r in rows] == [0, 1, 2]
    assert all(r["tensors_match_file"] and r["all_keys_lora"] and r["snapshot_sha256_ok"] for r in rows)
    rep = IC.check_snapshots(str(tmp_path / "snap"))
    assert rep["pass"] and rep["per_sync"][0]["lora_B_norm"] == 0 and rep["per_sync"][1]["rel_delta"] > 0


def test_sync_check_detects_file_mismatch(tmp_path, monkeypatch):
    monkeypatch.setenv(SC.DIR_ENV, str(tmp_path / "snap"))
    mod = _fake_module(_adapters(1), corrupt=True)
    SC.patch(mod)
    asyncio.run(mod.FSDPPolicyWorkerBase()._save_lora_adapters_and_sync(None, str(tmp_path / "sync"), None))
    row = json.loads(open(tmp_path / "snap" / "manifest.jsonl").readline())
    assert row["tensors_match_file"] is False
    assert not IC.check_snapshots(str(tmp_path / "snap"))["pass"]


def test_snapshot_check_flags_unchanged_adapter(tmp_path, monkeypatch):
    monkeypatch.setenv(SC.DIR_ENV, str(tmp_path / "snap"))
    same = _adapters(2)
    same[1] = {k: v.clone() for k, v in same[0].items()}       # weights did not move between syncs
    mod = _fake_module(same)
    SC.patch(mod)
    w = mod.FSDPPolicyWorkerBase()
    for _ in range(2):
        asyncio.run(w._save_lora_adapters_and_sync(None, str(tmp_path / "sync"), None))
    assert not IC.check_snapshots(str(tmp_path / "snap"))["pass"]


def test_resume_check_bytewise(tmp_path):
    ad = _adapters(3)
    for d, t in (("pre/sync_002", ad[2]), ("post/sync_000", ad[2]), ("bad/sync_000", ad[1])):
        os.makedirs(tmp_path / d)
        save_file(t, str(tmp_path / d / "adapter_model.safetensors"))
    assert IC.check_resume(str(tmp_path / "pre"), 2, str(tmp_path / "post"))["pass"]
    r = IC.check_resume(str(tmp_path / "pre"), 2, str(tmp_path / "bad"))
    assert not r["pass"] and r["n_mismatched"] == 1


def test_ckpt_check(tmp_path):
    pol = tmp_path / "global_step_4" / "policy"
    os.makedirs(pol)
    json.dump({"trainable_keys": ["a", "b"]}, open(pol / "adapter_only.json", "w"))
    p = torch.nn.Parameter(torch.randn(3))
    opt = torch.optim.AdamW([p], lr=1e-3)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    for _ in range(4):
        p.grad = torch.randn(3)
        opt.step()
        sch.step()
    torch.save(opt.state_dict(), pol / "optim_world_size_1_rank_0.pt")
    torch.save({"lr_scheduler": sch.state_dict(), "rng": {"cpu": torch.get_rng_state()}},
               pol / "extra_state_world_size_1_rank_0.pt")
    assert IC.check_ckpt(str(tmp_path / "global_step_4"), 4)["pass"]
    assert not IC.check_ckpt(str(tmp_path / "global_step_4"), 5)["pass"]


def test_replay_row_alignment():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "V2", "cloud", "diagnostics"))
    import sync_replay as SR
    # row 0: 2 pad + prompt [5,6] + response [7,8,9]; row 1: prompt [1,2,3] + response [4,5,6,7] (no pad)
    seq = torch.tensor([[0, 0, 5, 6, 7, 8, 9], [1, 2, 3, 4, 5, 6, 7]])
    att = torch.tensor([[0, 0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1]])
    lm = torch.tensor([[0, 1, 0, 1], [1, 1, 0, 1]])            # right-aligned, R = 4
    rl = torch.tensor([[0.0, -0.7, 0.0, -0.9], [-0.4, -0.5, 0.0, -0.7]])
    rows = SR.rows_from_batch({"sequences": seq, "attention_mask": att, "loss_mask": lm, "rollout_logprobs": rl}, 8)
    r0, r1 = rows
    assert [r0["tokens"][p] for p, _ in r0["pos"]] == [7, 9] and [lp for _, lp in r0["pos"]] == pytest.approx([-0.7, -0.9])
    assert [r1["tokens"][p] for p, _ in r1["pos"]] == [4, 5, 7]
