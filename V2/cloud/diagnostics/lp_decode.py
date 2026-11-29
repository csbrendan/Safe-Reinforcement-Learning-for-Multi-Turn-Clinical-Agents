"""Decode-path logprob probe: vLLM samples continuations (temp 1.0, as in training) and returns each sampled token's
logprob; HF rescores prompt+continuation. Compares on generated tokens only, by token position within the turn.
usage: lp_decode.py vllm|hf <model_dir> <ids.json from lp_probe> <out.json>"""
import json, sys
phase, model, ids_path, out = sys.argv[1:5]
if phase == "vllm":
    from vllm import LLM, SamplingParams
    seqs = [d["ids"] for d in json.load(open(ids_path))]
    prompts = []
    for s in seqs:   # cut each transcript at several points (end of a user turn, mid-length), as rollout prefixes
        for frac in (0.3, 0.6, 0.9):
            cut = int(len(s) * frac)
            prompts.append(s[:cut])
    import os
    lora = os.environ.get("LORA_DIR")
    kw = {"enable_lora": True, "max_lora_rank": 32} if lora else {}
    llm = LLM(model=model, dtype="bfloat16", gpu_memory_utilization=0.35, max_model_len=4096, seed=1, enforce_eager=False, **kw)
    sp = SamplingParams(n=4, temperature=1.0, max_tokens=200, logprobs=0, stop_token_ids=[1, 106], seed=1)
    if lora:
        from vllm.lora.request import LoRARequest
        res = llm.generate([{"prompt_token_ids": p} for p in prompts], sp, lora_request=LoRARequest("zero", 1, lora))
    else:
        res = llm.generate([{"prompt_token_ids": p} for p in prompts], sp)
    data = []
    for p, r in zip(prompts, res):
        for o in r.outputs:
            lps = [list(d.values())[0].logprob if len(d) == 1 else d[t].logprob for d, t in zip(o.logprobs, o.token_ids)]
            data.append({"prompt": p, "gen": list(o.token_ids), "vllm": lps})
    json.dump(data, open(out, "w"))
    print("samples", len(data), "gen tokens", sum(len(d["gen"]) for d in data))
else:
    import torch
    from transformers import AutoModelForCausalLM
    data = json.load(open(out))
    m = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    diffs, first, rest = [], [], []
    for d in data:
        ids = torch.tensor([d["prompt"] + d["gen"]]).cuda()
        with torch.no_grad():
            lg = m(ids).logits[0].float()
        P = len(d["prompt"])
        lp = torch.log_softmax(lg[P - 1:-1], -1).gather(-1, ids[0, P:, None])[:, 0].tolist()
        for i, (a, b) in enumerate(zip(lp, d["vllm"])):
            diffs.append(abs(a - b)); (first if i == 0 else rest).append(abs(a - b))
    s = sorted(diffs)
    f = lambda v: round(sum(v) / max(1, len(v)), 4)  # noqa: E731
    print(f"decode-path |dlogp|: n={len(diffs)} mean={f(diffs)} median={s[len(s)//2]:.4f} p99={s[int(.99*len(s))]:.3f} max={s[-1]:.3f} | first token of turn {f(first)} | rest {f(rest)}")
