"""How much log-prob mass sits on the 4B checkpoint's extra vocab rows (262144..262207)? If vLLM normalises over the
tokenizer's 262,144 tokens and the trainer over all 262,208, each token's log-prob is offset by log(Z_full/Z_tok)."""
import json, sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
model_dir, ids_path = sys.argv[1], sys.argv[2]
tok = AutoTokenizer.from_pretrained(model_dir)
m = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
V = len(tok)
print("tokenizer len", V, "| model vocab", m.config.get_text_config().vocab_size, "| lm_head rows", m.get_output_embeddings().weight.shape[0])
offs, extra_mass = [], []
for d in json.load(open(ids_path)):
    ids = torch.tensor([d["ids"]]).cuda()
    with torch.no_grad():
        lg = m(ids).logits[0].float()
    if lg.shape[-1] <= V:
        print("no extra rows"); break
    z_full = torch.logsumexp(lg, -1); z_tok = torch.logsumexp(lg[:, :V], -1)
    offs += (z_full - z_tok).tolist()
    extra_mass += torch.softmax(lg, -1)[:, V:].sum(-1).tolist()
if offs:
    s = sorted(offs)
    print(f"positions {len(offs)} | log(Z_full/Z_tok): mean {sum(offs)/len(offs):.4f} median {s[len(s)//2]:.4f} "
          f"p90 {s[int(.9*len(s))]:.4f} max {s[-1]:.4f} | mean prob mass on extra rows {sum(extra_mass)/len(extra_mass):.4f}")
