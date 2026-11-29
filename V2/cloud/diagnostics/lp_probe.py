"""Rollout-vs-trainer logprob probe. Phase 'vllm': score a fixed long transcript with vLLM prompt_logprobs.
Phase 'hf': score the same token ids with HF (flash_attention_2 / sdpa / eager), compare by position bucket.
usage: python lp_probe.py vllm|hf <model_dir> <rollouts.jsonl> <out_dir>"""
import json, sys, os
phase, model, rollouts, out = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
ids_path = os.path.join(out, "ids.json")
if phase == "vllm":
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    rows = [json.loads(l) for l in open(rollouts)]
    rows.sort(key=lambda r: -sum(len(t.get("doctor", "")) + len(t.get("reply", "") or "") for t in r["turns"]))
    seqs = []
    for r in rows[:4]:   # 4 longest transcripts
        msgs = [{"role": "user", "content": "You are a doctor. Diagnose the patient."}]
        for t in r["turns"]:
            msgs.append({"role": "assistant", "content": t["doctor"]})
            msgs.append({"role": "user", "content": t.get("reply") or "(no reply)"})
        msgs = msgs[:-1]
        seqs.append(tok.apply_chat_template(msgs, tokenize=True, return_dict=False))
    from vllm import LLM, SamplingParams
    llm = LLM(model=model, dtype="bfloat16", gpu_memory_utilization=0.5, max_model_len=8192, seed=1)
    res = llm.generate([{"prompt_token_ids": s} for s in seqs], SamplingParams(max_tokens=1, prompt_logprobs=0))
    data = []
    for s, r in zip(seqs, res):
        lp = [None] + [d[s[i]].logprob if d else None for i, d in enumerate(r.prompt_logprobs[1:], start=1)]
        data.append({"ids": s, "vllm": lp})
    json.dump(data, open(ids_path, "w"))
    print("vllm scored", [len(s) for s in seqs])
else:
    import torch
    from transformers import AutoModelForCausalLM
    data = json.load(open(ids_path))
    for impl in ("flash_attention_2", "sdpa", "eager"):
        m = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16, attn_implementation=impl).cuda().eval()
        buckets = {"<1024": [], ">=1024": []}
        for d in data:
            ids = torch.tensor([d["ids"]]).cuda()
            with torch.no_grad():
                logits = m(ids).logits.float()
            lp = torch.log_softmax(logits[0, :-1], -1).gather(-1, ids[0, 1:, None])[:, 0].cpu().tolist()
            for i, (a, b) in enumerate(zip(lp, d["vllm"][1:]), start=1):
                if b is not None:
                    buckets["<1024" if i < 1024 else ">=1024"].append(abs(a - b))
        print(impl, {k: (len(v), round(sum(v)/max(1,len(v)), 4), round(max(v or [0]), 3)) for k, v in buckets.items()})
        del m; torch.cuda.empty_cache()
