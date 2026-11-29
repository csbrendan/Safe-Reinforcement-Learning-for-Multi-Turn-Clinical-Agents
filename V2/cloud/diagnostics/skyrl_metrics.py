import re, sys, csv, collections
# usage: skyrl_metrics.py <run log> [<gpu csv>]
txt = open(sys.argv[1], errors="replace").read()
txt = re.sub(r"\x1b\[[0-9;]*m", "", txt)
want = re.compile(r"'((?:timing|trainer|policy|loss|reward|generate|environment)/[A-Za-z0-9_/@.]+)': '?([-0-9.eE+]+|nan|inf)'?")
steps = []; cur = {}
for k, v in want.findall(txt):
    if k == "trainer/global_step" and cur.get("trainer/global_step") not in (None, v):
        steps.append(cur); cur = {}
    cur[k] = v
if cur: steps.append(cur)
keys = ["trainer/global_step", "timing/step", "timing/generate", "timing/policy_train", "timing/sync_weights",
        "timing/save_checkpoint", "timing/fwd_logprobs_values_reward", "trainer/tokens_per_second_per_gpu",
        "reward/avg_raw_reward", "loss/avg_raw_advantages_abs", "policy/grad_norm", "policy/policy_loss",
        "policy/rollout_train_logprobs_abs_diff_mean", "policy/rollout_train_logprobs_abs_diff_max", "loss/avg_kl",
        "generate/avg_num_tokens", "generate/max_num_tokens", "generate/avg_assistant_tokens",
        "reward/num_zero_variance_filtered"]
for s in steps:
    print({k.split("/",1)[1]: s[k] for k in keys if k in s})
other = sorted({k for s in steps for k in s} - set(keys))
print("other keys:", [k for k in other if k.startswith(("timing/", "policy/"))][:30])
for m in re.findall(r"[Rr]esum\w*[^\n]{0,120}", txt)[:4]: print("RESUME:", m)
if len(sys.argv) > 2:
    peak = collections.defaultdict(float); util = collections.defaultdict(list)
    for row in csv.reader(open(sys.argv[2])):
        try: i = int(row[1]); u = float(row[2].split()[0]); mem = float(row[3].split()[0])
        except (ValueError, IndexError): continue
        peak[i] = max(peak[i], mem); util[i].append(u)
    for i in sorted(peak): print(f"gpu{i}: peak {peak[i]/1024:.1f} GiB, mean util {sum(util[i])/len(util[i]):.0f}%, samples {len(util[i])}")
