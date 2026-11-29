"""Adapter-only checkpoints for SkyRL FSDP LoRA runs (opt-in: V2_ADAPTER_ONLY_CKPT=1).

At SkyRL 6279604, `FSDPStrategy.save_checkpoint` writes `model.state_dict()` per rank: the frozen base weights plus
the LoRA adapter. That came to 56 GB and ~60 s per save for MedGemma 27B on 2026-11-29
(V2/cloud/feasibility_2026-11-29.md). This module wraps SkyRL's own save/load instead of forking them:

  save: for the duration of SkyRL's save, the top-level model's state_dict() returns only the TRAINABLE tensors
        (the LoRA A/B matrices, as FSDP2 DTensor shards). Everything else SkyRL saves is untouched: optimizer
        state, LR scheduler, RNG state, client/trainer state, HF configs and the PEFT `lora_adapter/` export. Rank 0
        then writes `adapter_only.json` with the exact trainable-key list and the base model path.
  load: if `adapter_only.json` is present, SkyRL's load runs with strict=False and every model.load_state_dict call
        is verified: the checkpoint must hold exactly the live model's trainable keys (no more, no fewer), all of them
        must load, and the base model must match. Base weights come from `trainer.policy.model.path`, already
        loaded before resume. Checkpoints without the marker load through SkyRL's original code path.

Faithful recovery = identical trainable weights + optimizer + scheduler + RNG + trainer state, given the same
frozen base. Verified on CPU by tests/test_v2_adapter_ckpt.py (save/kill/reload/continue == uninterrupted run,
bitwise). Must still be validated on the real FSDP2 multi-GPU path before use (see V2/cloud/README.md).
"""
from __future__ import annotations

import json
import os
from collections import OrderedDict
from contextlib import contextmanager

MARKER = "adapter_only.json"
FORMAT = "v2-adapter-only-1"
TARGET_MODULE = "skyrl.backends.skyrl_train.distributed.fsdp_strategy"
ENV_FLAG = "V2_ADAPTER_ONLY_CKPT"


def trainable_keys(module) -> list[str]:
    """Names of parameters with requires_grad (LoRA A/B under PEFT), sorted."""
    return sorted(n for n, p in module.named_parameters() if p.requires_grad)


def trainable_shapes(module) -> dict[str, list[int]]:
    """Global shapes of the trainable parameters (DTensor .shape is the global shape, independent of world size)."""
    return {n: list(p.shape) for n, p in module.named_parameters() if p.requires_grad}


@contextmanager
def adapter_only_state_dict(module, keys: list[str]):
    """Temporarily make module.state_dict() return only `keys` (raises if any is missing)."""
    orig = module.state_dict
    want = set(keys)

    def state_dict(*args, **kwargs):
        full = orig(*args, **kwargs)
        missing = want - set(full)
        if missing:
            raise RuntimeError(f"adapter-only save: {len(missing)} trainable keys absent from state_dict, e.g. "
                               f"{sorted(missing)[:3]}")
        return OrderedDict((k, v) for k, v in full.items() if k in want)

    module.state_dict = state_dict
    try:
        yield
    finally:
        del module.state_dict


@contextmanager
def verified_partial_load(module, keys: list[str]):
    """Temporarily make module.load_state_dict() a strict-on-the-adapter, non-strict-on-the-base load."""
    orig = module.load_state_dict
    want = set(keys)
    calls = []

    def load_state_dict(state_dict, strict=True, *args, **kwargs):
        got = set(state_dict)
        if got != want:
            raise RuntimeError(f"adapter-only load: checkpoint keys != live trainable keys "
                               f"(extra {sorted(got - want)[:3]}, missing {sorted(want - got)[:3]})")
        result = orig(state_dict, False, *args, **kwargs)
        not_loaded = want & set(result.missing_keys)
        if not_loaded or result.unexpected_keys:
            raise RuntimeError(f"adapter-only load: not loaded {sorted(not_loaded)[:3]}, "
                               f"unexpected {list(result.unexpected_keys)[:3]}")
        calls.append(len(got))
        return result

    module.load_state_dict = load_state_dict
    try:
        yield calls
    finally:
        del module.load_state_dict
    if not calls:
        raise RuntimeError("adapter-only load: model.load_state_dict was never called")


def _inner(model, wrapper_cls):
    return model.model if wrapper_cls is not None and isinstance(model, wrapper_cls) else model


def _base_name(module) -> str | None:
    cfg = getattr(module, "config", None)
    if cfg is None and hasattr(module, "get_base_model"):
        cfg = getattr(module.get_base_model(), "config", None)
    return getattr(cfg, "_name_or_path", None)


def _barrier() -> None:
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
    except ImportError:  # pragma: no cover
        pass


def patch(strategy_module) -> bool:
    """Patch strategy_module.FSDPStrategy in place (idempotent). `strategy_module` is SkyRL's fsdp_strategy module or
    a stand-in exposing FSDPStrategy, io (exists/open_file) and optionally HFModelWrapper."""
    cls = strategy_module.FSDPStrategy
    if getattr(cls, "_v2_adapter_only", False):
        return False
    sio = strategy_module.io
    wrapper = getattr(strategy_module, "HFModelWrapper", None)
    orig_save, orig_load = cls.save_checkpoint, cls.load_checkpoint

    def save_checkpoint(self, model, ckpt_dir, node_local_rank, *args, **kwargs):
        inner = _inner(model, wrapper)
        keys = trainable_keys(inner)
        if not keys:
            raise RuntimeError("adapter-only checkpointing needs a LoRA model (no trainable parameters found)")
        with adapter_only_state_dict(inner, keys):
            out = orig_save(self, model, ckpt_dir, node_local_rank, *args, **kwargs)
        if self.is_rank_0():
            with sio.open_file(os.path.join(ckpt_dir, MARKER), "w") as f:
                json.dump({"format": FORMAT, "base_model": _base_name(inner), "n_trainable": len(keys),
                           "trainable_keys": keys, "trainable_shapes": trainable_shapes(inner)}, f, indent=1)
        _barrier()
        return out

    def load_checkpoint(self, model, ckpt_dir, *args, **kwargs):
        marker = os.path.join(ckpt_dir, MARKER) if ckpt_dir is not None else None
        if marker is None or not sio.exists(marker):
            return orig_load(self, model, ckpt_dir, *args, **kwargs)
        with sio.open_file(marker, "r") as f:
            meta = json.load(f)
        if meta.get("format") != FORMAT:
            raise RuntimeError(f"unknown adapter-only checkpoint format {meta.get('format')!r}")
        inner = _inner(model, wrapper)
        keys = trainable_keys(inner)
        shapes = trainable_shapes(inner)
        if keys != meta["trainable_keys"] or shapes != meta.get("trainable_shapes", shapes):
            bad = [k for k in keys if meta.get("trainable_shapes", {}).get(k) not in (None, shapes[k])][:2]
            raise RuntimeError("adapter-only load: live LoRA layout differs from the checkpoint "
                               f"({len(keys)} vs {meta['n_trainable']} trainable tensors; shape mismatch e.g. {bad})")
        base = _base_name(inner)
        if meta.get("base_model") and base and os.path.basename(os.path.normpath(base)) != \
                os.path.basename(os.path.normpath(meta["base_model"])):
            raise RuntimeError(f"adapter-only load: base model {base!r} != checkpoint's {meta['base_model']!r}")
        kwargs["load_module_strict"] = False
        with verified_partial_load(inner, keys):
            return orig_load(self, model, ckpt_dir, *args, **kwargs)

    cls.save_checkpoint, cls.load_checkpoint = save_checkpoint, load_checkpoint
    cls._v2_adapter_only = True
    print(f"[v2-adapter-ckpt] patched {cls.__module__}.{cls.__name__} (pid {os.getpid()})", flush=True)
    return True


def install_import_hook(target: str = TARGET_MODULE) -> None:
    """Patch `target` as soon as it is imported (or now, if it already is). Used from V2/skyrl/site/sitecustomize.py
    so every Ray worker process gets the patch without changes to SkyRL."""
    import importlib.abc
    import importlib.util
    import sys

    if target in sys.modules:
        patch(sys.modules[target])
        return

    class _V2AdapterCkptFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target_mod=None):
            if name != target:
                return None
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec(name)
            if spec is None or spec.loader is None:
                return spec
            orig_exec = spec.loader.exec_module

            def exec_module(module):
                orig_exec(module)
                patch(module)
            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _V2AdapterCkptFinder())
