"""Adapter-only checkpointing (V2/skyrl/adapter_ckpt.py) on CPU, against a stand-in that copies SkyRL 6279604's
FSDPStrategy.save_checkpoint / load_checkpoint semantics (per-rank torch.save of model.state_dict(), optimizer,
scheduler and RNG; load_state_dict(strict=load_module_strict)). The FSDP2 multi-GPU path still needs a pod test."""
from __future__ import annotations

import os
import sys
import types

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

from V2.skyrl import adapter_ckpt as A  # noqa: E402


class _IO:
    exists = staticmethod(os.path.exists)

    @staticmethod
    def open_file(path, mode):
        return open(path, mode)


class FakeFSDPStrategy:
    """Mirrors the save/load logic of skyrl/backends/skyrl_train/distributed/fsdp_strategy.py (world size 1)."""
    world_size = 1

    def is_rank_0(self):
        return True

    def save_checkpoint(self, model, ckpt_dir, node_local_rank, optimizer=None, scheduler=None, client_state={},
                        tag=None, tokenizer=None):
        os.makedirs(ckpt_dir, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(ckpt_dir, "model_world_size_1_rank_0.pt"))
        torch.save(optimizer.state_dict() if optimizer else {}, os.path.join(ckpt_dir, "optim_world_size_1_rank_0.pt"))
        torch.save({"lr_scheduler": scheduler.state_dict() if scheduler else {}, "client_state": client_state,
                    "rng": torch.get_rng_state()}, os.path.join(ckpt_dir, "extra_state_world_size_1_rank_0.pt"))

    def load_checkpoint(self, model, ckpt_dir, optimizer=None, scheduler=None, tag=None, load_module_strict=True,
                        load_optimizer_states=True, load_lr_scheduler_states=True):
        sd = torch.load(os.path.join(ckpt_dir, "model_world_size_1_rank_0.pt"), weights_only=False)
        extra = torch.load(os.path.join(ckpt_dir, "extra_state_world_size_1_rank_0.pt"), weights_only=False)
        model.load_state_dict(sd, strict=load_module_strict)
        if optimizer is not None and load_optimizer_states:
            optimizer.load_state_dict(torch.load(os.path.join(ckpt_dir, "optim_world_size_1_rank_0.pt"),
                                                 weights_only=False))
        if scheduler is not None and load_lr_scheduler_states:
            scheduler.load_state_dict(extra["lr_scheduler"])
        torch.set_rng_state(extra["rng"])
        return ckpt_dir, {"client_state": extra["client_state"]}


def fake_module():
    cls = type("FSDPStrategy", (FakeFSDPStrategy,), {})
    return types.SimpleNamespace(FSDPStrategy=cls, io=_IO)


def build(lora_seed=1, r=4):
    torch.manual_seed(0)  # frozen base: identical across runs
    cfg = transformers.LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
    base = transformers.LlamaForCausalLM(cfg)
    base.config._name_or_path = "/models/tiny-base"
    torch.manual_seed(lora_seed)
    model = peft.get_peft_model(base, peft.LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.0,
                                                     target_modules="all-linear"))
    torch.nn.init.normal_(next(p for n, p in model.named_parameters() if "lora_B" in n), std=0.02)  # nonzero B
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0 / (1 + s))
    return model, opt, sched


def step(model, opt, sched):
    x = torch.randint(0, 64, (2, 12))  # data from the global RNG: RNG restore matters
    loss = model(input_ids=x, labels=x).loss
    loss.backward()
    opt.step()
    sched.step()
    opt.zero_grad()


def trainable(model):
    return {k: v.detach().clone() for k, v in model.named_parameters() if v.requires_grad}


def test_saves_only_adapter_plus_full_training_state(tmp_path):
    mod = fake_module()
    A.patch(mod)
    s = mod.FSDPStrategy()
    model, opt, sched = build()
    torch.manual_seed(5)
    step(model, opt, sched)
    s.save_checkpoint(model, str(tmp_path), 0, optimizer=opt, scheduler=sched)
    sd = torch.load(tmp_path / "model_world_size_1_rank_0.pt", weights_only=False)
    keys = A.trainable_keys(model)
    assert sorted(sd) == keys and all("lora_" in k for k in keys)
    nbytes = lambda d: sum(v.numel() * v.element_size() for v in d.values())  # noqa: E731
    assert nbytes(sd) < nbytes(model.state_dict()) / 2   # tiny model; at 27B r32 it is ~0.5% of the full state
    assert (tmp_path / A.MARKER).exists()
    assert torch.load(tmp_path / "optim_world_size_1_rank_0.pt", weights_only=False)["state"]  # optimizer kept


def test_kill_and_resume_matches_uninterrupted_run_bitwise(tmp_path):
    # uninterrupted: 3 steps
    model_a, opt_a, sched_a = build()
    torch.manual_seed(5)
    for _ in range(3):
        step(model_a, opt_a, sched_a)
    # interrupted: 1 step, save, "kill", rebuild with a DIFFERENT LoRA init and scrambled RNG, load, 2 steps
    mod = fake_module()
    A.patch(mod)
    s = mod.FSDPStrategy()
    model_b, opt_b, sched_b = build()
    torch.manual_seed(5)
    step(model_b, opt_b, sched_b)
    s.save_checkpoint(model_b, str(tmp_path), 0, optimizer=opt_b, scheduler=sched_b)
    del model_b, opt_b, sched_b
    model_c, opt_c, sched_c = build(lora_seed=99)
    torch.manual_seed(12345)
    s.load_checkpoint(model_c, str(tmp_path), optimizer=opt_c, scheduler=sched_c)
    for _ in range(2):
        step(model_c, opt_c, sched_c)
    ta, tc = trainable(model_a), trainable(model_c)
    assert ta.keys() == tc.keys() and all(torch.equal(ta[k], tc[k]) for k in ta)
    assert sched_a.get_last_lr() == sched_c.get_last_lr()
    sa, sc = opt_a.state_dict()["state"], opt_c.state_dict()["state"]
    assert all(torch.equal(sa[i]["exp_avg"], sc[i]["exp_avg"]) and torch.equal(sa[i]["exp_avg_sq"], sc[i]["exp_avg_sq"])
               for i in sa)
    # and the frozen base is untouched
    fa = {k: v for k, v in model_a.state_dict().items() if k not in ta}
    fc = {k: v for k, v in model_c.state_dict().items() if k not in tc}
    assert all(torch.equal(fa[k], fc[k]) for k in fa)


def test_refuses_different_lora_layout(tmp_path):
    mod = fake_module()
    A.patch(mod)
    s = mod.FSDPStrategy()
    model, opt, sched = build(r=4)
    s.save_checkpoint(model, str(tmp_path), 0, optimizer=opt, scheduler=sched)
    model8, opt8, sched8 = build(r=8)
    with pytest.raises(RuntimeError, match="layout differs"):
        s.load_checkpoint(model8, str(tmp_path), optimizer=opt8, scheduler=sched8)


def test_refuses_different_base_model(tmp_path):
    mod = fake_module()
    A.patch(mod)
    s = mod.FSDPStrategy()
    model, opt, sched = build()
    s.save_checkpoint(model, str(tmp_path), 0, optimizer=opt, scheduler=sched)
    other, opt2, sched2 = build()
    other.base_model.model.config._name_or_path = "/models/another-base"
    with pytest.raises(RuntimeError, match="base model"):
        s.load_checkpoint(other, str(tmp_path), optimizer=opt2, scheduler=sched2)


def test_full_checkpoint_without_marker_uses_original_strict_path(tmp_path):
    mod = fake_module()
    model, opt, sched = build()
    mod.FSDPStrategy().save_checkpoint(model, str(tmp_path), 0, optimizer=opt, scheduler=sched)  # unpatched: full
    A.patch(mod)
    model2, opt2, sched2 = build(lora_seed=7)
    mod.FSDPStrategy().load_checkpoint(model2, str(tmp_path), optimizer=opt2, scheduler=sched2)
    t1, t2 = trainable(model), trainable(model2)
    assert all(torch.equal(t1[k], t2[k]) for k in t1)


def test_patch_is_idempotent_and_needs_lora(tmp_path):
    mod = fake_module()
    assert A.patch(mod) is True and A.patch(mod) is False
    base = transformers.LlamaForCausalLM(transformers.LlamaConfig(vocab_size=16, hidden_size=8, intermediate_size=16,
                                                                  num_hidden_layers=1, num_attention_heads=2))
    for p in base.parameters():
        p.requires_grad_(False)
    with pytest.raises(RuntimeError, match="LoRA"):
        mod.FSDPStrategy().save_checkpoint(base, str(tmp_path), 0)


def test_import_hook_patches_module_on_first_import(tmp_path, monkeypatch):
    pkg = tmp_path / "fakeskyrl_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "fsdp_strategy.py").write_text(
        "import os\nclass FSDPStrategy:\n    def save_checkpoint(self,*a,**k): pass\n"
        "    def load_checkpoint(self,*a,**k): pass\n"
        "class io:\n    exists=staticmethod(os.path.exists)\n    open_file=staticmethod(open)\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    A.install_import_hook("fakeskyrl_pkg.fsdp_strategy")
    import fakeskyrl_pkg.fsdp_strategy as fs  # noqa: E402
    assert getattr(fs.FSDPStrategy, "_v2_adapter_only", False)
    sys.modules.pop("fakeskyrl_pkg.fsdp_strategy", None)


def test_sitecustomize_hook_installs_in_fresh_interpreter():
    import subprocess
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {**os.environ, "V2_ADAPTER_ONLY_CKPT": "1",
           "PYTHONPATH": os.pathsep.join([os.path.join(repo, "V2", "skyrl", "site"), repo])}
    code = ("import sys; print(any(type(f).__name__ == '_V2AdapterCkptFinder' for f in sys.meta_path) or "
            "'skyrl.backends.skyrl_train.distributed.fsdp_strategy' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and out.stdout.strip() == "True", out.stderr
    env["V2_ADAPTER_ONLY_CKPT"] = "0"
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
    assert out.stdout.strip() == "False"
