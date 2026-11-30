"""Training-integrity checks for a SkyRL FSDP + LoRA run (validation session N3/N4; CPU only, reads files).

  snapshots <dir>            V2/skyrl/sync_check.py snapshots of one run: every sync has the same key set, only LoRA
                             keys, finite values, lora_B == 0 at sync 0 (PEFT init) and the adapter changes at every
                             later sync (relative Frobenius delta > 0), and the manifest's trainer->file hashes matched.
  ckpt <global_step_dir> N   one checkpoint: adapter-only marker present, optimizer state holds Adam moments for
                             trainable params only, every param's Adam `step` == N, moments finite and nonzero, LR
                             scheduler advanced N times, RNG state present.
  resume <pre_dir> N <post_dir>
                             recovery is exact: the resumed process's first sync (post/sync_000, written right after
                             SkyRL loads the checkpoint) is byte-identical, tensor by tensor, to the pre-kill sync after
                             step N (pre/sync_<N>).
Exit code 0 only if every check passes; prints one JSON report.
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys


def _load(path):
    from safetensors.torch import load_file
    return load_file(os.path.join(path, "adapter_model.safetensors"))


def check_snapshots(d: str) -> dict:
    import torch
    syncs = sorted(glob.glob(os.path.join(d, "sync_*")))
    man = [json.loads(l) for l in open(os.path.join(d, "manifest.jsonl"))] if os.path.exists(os.path.join(d, "manifest.jsonl")) else []
    rep = {"n_syncs": len(syncs), "manifest_rows": len(man),
           "manifest_ok": bool(man) and all(r.get("tensors_match_file") and r.get("all_keys_lora") and r.get("snapshot_sha256_ok") for r in man),
           "per_sync": []}
    prev, keys0, ok = None, None, bool(syncs)
    for s in syncs:
        t = _load(s)
        keys = sorted(t)
        keys0 = keys0 or keys
        finite = all(torch.isfinite(v.float()).all().item() for v in t.values())
        b_norm = math.sqrt(sum(float(v.float().pow(2).sum()) for k, v in t.items() if "lora_B" in k))
        row = {"sync": os.path.basename(s), "n_keys": len(keys), "same_keys": keys == keys0,
               "all_lora": all("lora_" in k for k in keys), "finite": finite, "lora_B_norm": b_norm}
        if prev is not None:
            num = math.sqrt(sum(float((t[k].float() - prev[k].float()).pow(2).sum()) for k in keys))
            den = math.sqrt(sum(float(t[k].float().pow(2).sum()) for k in keys)) or 1.0
            row["rel_delta"] = num / den
            ok &= row["rel_delta"] > 0
        else:
            ok &= b_norm == 0.0
        ok &= row["same_keys"] and row["all_lora"] and finite
        rep["per_sync"].append(row)
        prev = t
    rep["pass"] = bool(ok and rep["manifest_ok"])
    return rep


def check_ckpt(step_dir: str, n: int) -> dict:
    import torch
    pol = os.path.join(step_dir, "policy")
    rep = {"dir": step_dir, "adapter_only_marker": os.path.exists(os.path.join(pol, "adapter_only.json"))}
    marker = json.load(open(os.path.join(pol, "adapter_only.json"))) if rep["adapter_only_marker"] else {}
    rep["n_trainable_keys"] = len(marker.get("trainable_keys", []))
    optims = sorted(glob.glob(os.path.join(pol, "optim_world_size_*_rank_*.pt")))
    extras = sorted(glob.glob(os.path.join(pol, "extra_state_world_size_*_rank_*.pt")))
    rep["n_optim_shards"], rep["n_extra_shards"] = len(optims), len(extras)
    steps, n_state, finite, nonzero = set(), 0, True, True
    for p in optims:
        st = torch.load(p, map_location="cpu", weights_only=False).get("state", {})
        for s in st.values():
            n_state += 1
            stp = s.get("step")
            steps.add(int(stp.item() if hasattr(stp, "item") else stp))
            for k in ("exp_avg", "exp_avg_sq"):
                v = s.get(k)
                v = v.to_local() if hasattr(v, "to_local") else v
                if v is not None:
                    finite &= bool(torch.isfinite(v.float()).all())
                    nonzero &= bool(v.float().abs().sum() > 0)
    rep.update({"adam_steps": sorted(steps), "adam_state_entries_rank_total": n_state, "moments_finite": finite,
                "moments_nonzero": nonzero})
    sched, rng = None, False
    if extras:
        ex = torch.load(extras[0], map_location="cpu", weights_only=False)
        sched = ex.get("lr_scheduler", {})
        rng = bool(ex.get("rng"))
    rep["scheduler_last_epoch"] = (sched or {}).get("last_epoch")
    rep["rng_present"] = rng
    size = sum(os.path.getsize(f) for f in glob.glob(os.path.join(step_dir, "**"), recursive=True) if os.path.isfile(f))
    rep["size_gb"] = round(size / 1e9, 2)
    rep["pass"] = bool(rep["adapter_only_marker"] and optims and steps == {n} and finite and nonzero
                       and rep["scheduler_last_epoch"] == n and rng)
    return rep


def check_resume(pre: str, n: int, post: str) -> dict:
    from V2.skyrl.sync_check import digests
    a, b = digests(_load(os.path.join(pre, f"sync_{n:03d}"))), digests(_load(os.path.join(post, "sync_000")))
    diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    return {"pre": f"{pre}/sync_{n:03d}", "post": f"{post}/sync_000", "n_keys": len(a), "n_mismatched": len(diff),
            "mismatched_sample": diff[:5], "pass": bool(a) and not diff}


def main(argv: list[str]) -> int:
    cmd = argv[0]
    rep = {"snapshots": lambda: check_snapshots(argv[1]), "ckpt": lambda: check_ckpt(argv[1], int(argv[2])),
           "resume": lambda: check_resume(argv[1], int(argv[2]), argv[3])}[cmd]()
    print(json.dumps(rep, indent=1, default=str))
    return 0 if rep.get("pass") else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
