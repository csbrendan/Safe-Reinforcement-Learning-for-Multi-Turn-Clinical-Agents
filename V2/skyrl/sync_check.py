"""Direct weight-sync verification for SkyRL FSDP + LoRA (opt-in: V2_SYNC_CHECK=1, V2_SYNC_SNAPSHOT_DIR=<dir>).

SkyRL 6279604 syncs FSDP LoRA weights in disk mode: `FSDPPolicyWorkerBase._save_lora_adapters_and_sync` gathers the
LoRA tensors, rank 0 writes `adapter_model.safetensors` to `lora_sync_path`, and asks every vLLM server to reload it
in place under the same adapter name. A stable rollout/trainer log-prob gap is only indirect evidence that the reload
took effect. This module records what the trainer actually sent, so the served weights can be checked directly:

  1. trainer -> file: while the sync runs on rank 0, `safetensors.torch.save_file` is intercepted, each tensor's raw
     bytes are hashed, the written file is read back, and the hashes are compared (`tensors_match_file`);
  2. file snapshot: the adapter files are copied to <dir>/sync_<n>/ (n = 0 is the initial sync before step 1;
     sync n follows training step n, so step k's rollouts were generated with sync k-1);
  3. served == trainer: V2/cloud/diagnostics/sync_replay.py re-scores step k's dumped rollout tokens
     (trainer.dump_data_batch=true) in a fresh vLLM loading each snapshot, and checks that the recorded rollout
     log-probs match sync k-1 and not k-2 or the initial adapter.

One manifest line per sync goes to <dir>/manifest.jsonl. Never raises into training: on error it logs and records
`error` in the manifest.
"""
from __future__ import annotations

import functools
import hashlib
import json
import os
import shutil
import time

ENV_FLAG = "V2_SYNC_CHECK"
DIR_ENV = "V2_SYNC_SNAPSHOT_DIR"
TARGET = "skyrl.backends.skyrl_train.workers.fsdp.fsdp_worker"
FILES = ("adapter_model.safetensors", "adapter_config.json")


def tensor_digest(t) -> str:
    import torch
    x = t.detach().contiguous().cpu()
    if x.dtype in (torch.bfloat16, torch.float16):
        x = x.view(torch.int16)
    return hashlib.sha256(x.numpy().tobytes()).hexdigest()[:16]


def digests(tensors: dict) -> dict[str, str]:
    return {k: tensor_digest(v) for k, v in sorted(tensors.items())}


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def record_sync(n: int, lora_sync_path: str, sent: dict[str, str] | None, out_dir: str, lora_name: str = "") -> dict:
    """Compare the tensors handed to save_file with the file on disk, snapshot the files, return the manifest row."""
    from safetensors.torch import load_file
    row = {"sync": n, "time": time.time(), "pid": os.getpid(), "lora_name": lora_name, "path": lora_sync_path}
    f = os.path.join(lora_sync_path, FILES[0])
    on_disk = digests(load_file(f))
    row.update({"n_keys": len(on_disk), "file_sha256": file_sha256(f),
                "all_keys_lora": all("lora_" in k for k in on_disk),
                "tensors_match_file": sent is not None and sent == on_disk})
    snap = os.path.join(out_dir, f"sync_{n:03d}")
    os.makedirs(snap, exist_ok=True)
    for name in FILES:
        src = os.path.join(lora_sync_path, name)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(snap, name))
    row["snapshot"] = snap
    row["snapshot_sha256_ok"] = file_sha256(os.path.join(snap, FILES[0])) == row["file_sha256"]
    return row


def _wrap(orig):
    if getattr(orig, "_v2_sync", False):
        return orig
    counter = {"n": 0}

    @functools.wraps(orig)
    async def _save_lora_adapters_and_sync(self, peft_model, lora_sync_path, inference_engine_client, *a, **kw):
        import torch
        rank0 = not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
        out_dir = os.environ.get(DIR_ENV)
        if not (rank0 and out_dir):
            return await orig(self, peft_model, lora_sync_path, inference_engine_client, *a, **kw)
        import safetensors.torch as st
        captured: dict = {}
        real_save = st.save_file

        def save_file(tensors, filename, *sa, **skw):
            if os.path.basename(str(filename)) == FILES[0]:
                captured["d"] = digests(tensors)
            return real_save(tensors, filename, *sa, **skw)
        st.save_file = save_file
        try:
            result = await orig(self, peft_model, lora_sync_path, inference_engine_client, *a, **kw)
        finally:
            st.save_file = real_save
        n = counter["n"]
        counter["n"] += 1
        try:
            os.makedirs(out_dir, exist_ok=True)
            row = record_sync(n, lora_sync_path, captured.get("d"), out_dir, kw.get("lora_name", ""))
        except Exception as e:  # never break training
            row = {"sync": n, "error": f"{type(e).__name__}: {e}"}
        with open(os.path.join(out_dir, "manifest.jsonl"), "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"[v2-sync-check] sync {n}: {json.dumps({k: row.get(k) for k in ('n_keys', 'tensors_match_file', 'all_keys_lora', 'snapshot_sha256_ok', 'error')})}", flush=True)
        return result
    _save_lora_adapters_and_sync._v2_sync = True
    return _save_lora_adapters_and_sync


def patch(module) -> bool:
    cls = getattr(module, "FSDPPolicyWorkerBase", None)
    fn = getattr(cls, "_save_lora_adapters_and_sync", None) if cls is not None else None
    if fn is None or getattr(fn, "_v2_sync", False):
        return False
    cls._save_lora_adapters_and_sync = _wrap(fn)
    print(f"[v2-sync-check] patched {module.__name__}.FSDPPolicyWorkerBase (pid {os.getpid()})", flush=True)
    return True


def install_import_hooks() -> None:
    from V2.skyrl.import_hooks import on_import
    on_import(TARGET, patch)
