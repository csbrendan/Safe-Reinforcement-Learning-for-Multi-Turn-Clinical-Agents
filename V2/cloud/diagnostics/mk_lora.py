import sys, torch, peft
from transformers import AutoModelForCausalLM
m = AutoModelForCausalLM.from_pretrained(sys.argv[1], dtype=torch.bfloat16)
pm = peft.get_peft_model(m, peft.LoraConfig(r=32, lora_alpha=64, target_modules="all-linear", lora_dropout=0.0))
nz = sum(int(p.abs().sum() > 0) for n, p in pm.named_parameters() if "lora_B" in n)
print("lora_B nonzero tensors:", nz, "| targets:", sorted(pm.peft_config["default"].target_modules))
pm.save_pretrained(sys.argv[2])
