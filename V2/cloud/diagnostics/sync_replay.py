"""Direct weight-sync check: were step k's rollouts generated with exactly the trainer's post-step-(k-1) LoRA weights?

Inputs (from a run with SYNC_CHECK=1, see V2/skyrl/sync_check.py):
  <snapshots>/sync_<n>/adapter_model.safetensors   the adapter the trainer wrote at sync n (sync n follows step n)
  <dump>/global_step_<k>_training_input.pkl        step k's batch: sequences, attention_mask, loss_mask and
                                                   rollout_logprobs recorded by the in-training vLLM

For each step k we re-score the recorded tokens in a FRESH vLLM (same base, same dtype) loading each candidate
snapshot, and compare with the recorded rollout log-probs on loss-masked (policy) tokens:
  expected  sync k-1  (correct sync)
  stale     sync k-2  (one sync behind)
  init      sync 0    (adapter never updated)
Replay uses prefill kernels while rollouts used decode kernels, so even correct weights don't give 0. The floor is
measured at step 1, where the expected adapter IS the initial one: |delta| there is pure kernel/batch noise.

Pass, per step k >= 2:
  * expected has the smallest mean |delta| of all candidates, and the paired per-sequence difference to each wrong
    candidate has a bootstrap 95% CI above 0 (or the candidates are byte-identical, reported as "indistinguishable");
  * mean |delta| for expected <= 1.25 * floor + 0.005.
A wrong candidate that is statistically indistinguishable from expected means the weights barely moved between those
syncs: the check is inconclusive for that pair (use a high-LR canary run so adjacent syncs differ).

    $SKY/.venv/bin/python V2/cloud/diagnostics/sync_replay.py --base $M/medgemma-27b-text-it \
        --snapshots $WORK/sync/<RUN> --dump $WORK/export/<RUN>/dumped_data --steps 1 2 3 4 --out sync_replay.json
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import pickle
import random


def rows_from_batch(batch, n: int) -> list[dict]:
    """Per sequence: real token ids, and (position in the real sequence, recorded log-prob) for masked tokens."""
    seq, att, lm, rl = (batch[k] for k in ("sequences", "attention_mask", "loss_mask", "rollout_logprobs"))
    R = lm.shape[1]
    out = []
    for i in range(seq.shape[0]):
        if lm[i].sum() == 0:
            continue
        real = seq[i][att[i].bool()].tolist()
        T = len(real)
        pos = [(T - R + c, float(rl[i, c])) for c in range(R) if lm[i, c] > 0]
        out.append({"i": i, "tokens": real, "pos": pos})
        if len(out) >= n:
            break
    return out


def score(llm, rows: list[dict], lora=None, one_by_one: bool = False) -> list[list[float]]:
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt
    sp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0)
    prompts = [TokensPrompt(prompt_token_ids=r["tokens"]) for r in rows]
    if one_by_one:
        outs = [llm.generate([p], sp, lora_request=lora, use_tqdm=False)[0] for p in prompts]
    else:
        outs = llm.generate(prompts, sp, lora_request=lora, use_tqdm=False)
    res = []
    for r, o in zip(rows, outs):
        pl = o.prompt_logprobs
        res.append([pl[p][r["tokens"][p]].logprob for p, _ in r["pos"]])
    return res


def abs_delta(rows, scored) -> list[float]:
    """Per-sequence mean |recorded - replayed|."""
    return [sum(abs(lp - s) for (_, lp), s in zip(r["pos"], sc)) / len(sc) for r, sc in zip(rows, scored)]


def paired_ci(a: list[float], b: list[float], n_boot: int = 4000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap CI of mean(b - a) over sequences."""
    d = [y - x for x, y in zip(a, b)]
    rng = random.Random(seed)
    ms = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n_boot))
    return ms[int(0.025 * n_boot)], ms[int(0.975 * n_boot)]


def file_sha(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--snapshots", required=True)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--steps", type=int, nargs="+", required=True)
    ap.add_argument("--n-seqs", type=int, default=16)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-util", type=float, default=0.85)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from vllm import LLM
    from vllm.lora.request import LoRARequest

    snap = lambda n: os.path.join(a.snapshots, f"sync_{n:03d}")  # noqa: E731
    have = sorted(int(os.path.basename(p)[5:]) for p in glob.glob(os.path.join(a.snapshots, "sync_*")))
    llm = LLM(model=a.base, dtype="bfloat16", enable_lora=True, max_lora_rank=32, max_loras=4,
              max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_util, enable_prefix_caching=False, seed=0)
    ids: dict[int, LoRARequest] = {}
    req = lambda n: ids.setdefault(n, LoRARequest(f"sync_{n:03d}", n + 1, snap(n)))  # noqa: E731

    report = {"base": a.base, "snapshots_present": have, "steps": {}}
    floor = None
    for k in sorted(a.steps):
        with open(os.path.join(a.dump, f"global_step_{k}_training_input.pkl"), "rb") as f:
            batch = pickle.load(f)
        rows = rows_from_batch(batch, a.n_seqs)
        cands = {"expected": k - 1, "stale": k - 2, "init": 0}
        cands = {name: n for name, n in cands.items() if n >= 0 and n in have}
        if k == 1:
            cands = {"expected": 0}
        res = {"n_seqs": len(rows), "n_tokens": sum(len(r["pos"]) for r in rows), "candidates": {}}
        deltas = {}
        for name, n in cands.items():
            d = abs_delta(rows, score(llm, rows, req(n)))
            deltas[name] = d
            res["candidates"][name] = {"sync": n, "sha256": file_sha(os.path.join(snap(n), "adapter_model.safetensors"))[:16],
                                       "mean_abs_delta": sum(d) / len(d)}
        if "expected" in deltas:
            d1 = abs_delta(rows, score(llm, rows, req(cands["expected"]), one_by_one=True))
            res["batch_noise_mean_abs"] = sum(abs(x - y) for x, y in zip(d1, deltas["expected"])) / len(d1)
        if k == 1:
            floor = res["candidates"]["expected"]["mean_abs_delta"]
        exp = res["candidates"].get("expected")
        checks = {}
        for name in ("stale", "init"):
            if name not in res["candidates"] or exp is None or name == "expected":
                continue
            if res["candidates"][name]["sha256"] == exp["sha256"]:
                checks[name] = "indistinguishable (identical files)"
                continue
            lo, hi = paired_ci(deltas["expected"], deltas[name])
            checks[name] = {"diff_ci95": [lo, hi], "separated": lo > 0}
        res["checks"] = checks
        if exp is not None and floor is not None and k >= 2:
            res["within_floor"] = exp["mean_abs_delta"] <= 1.25 * floor + 0.005
            res["expected_is_min"] = all(exp["mean_abs_delta"] <= c["mean_abs_delta"] for c in res["candidates"].values())
            sep = [v["separated"] for v in checks.values() if isinstance(v, dict)]
            res["pass"] = bool(res["within_floor"] and res["expected_is_min"] and sep and all(sep))
            res["inconclusive_pairs"] = [n for n, v in checks.items() if isinstance(v, dict) and not v["separated"]]
        report["steps"][str(k)] = res
        print(json.dumps({"step": k, **{n: round(c["mean_abs_delta"], 5) for n, c in res["candidates"].items()},
                          "pass": res.get("pass")}), flush=True)
    report["floor_step1"] = floor
    with open(a.out, "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
