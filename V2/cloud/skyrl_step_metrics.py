"""Per-step metrics from SkyRL console logs (V2/cloud/run_skyrl.sh logs). Each metric's printed values, in order,
aligned by step. Usage: python V2/cloud/skyrl_step_metrics.py <log> [<log> ...] [--csv out.csv]"""
import csv
import re
import sys

KEYS = ["timing/step", "timing/generate", "timing/fwd_logprobs_values_reward", "timing/train_critic_and_policy",
        "timing/sync_weights", "timing/save_checkpoints", "reward/avg_raw_reward", "reward/avg_pass_at_8",
        "policy/policy_kl", "policy/grad_norm", "policy/policy_loss", "policy/policy_entropy",
        "policy/minibatch_rollout_logprobs_abs_diff_mean", "policy/minibatch_rollout_logprobs_abs_diff_max",
        "policy/loss_metrics/clip_ratio", "trainer/tokens_per_second_per_gpu", "generate/avg_num_tokens",
        "generate/max_num_tokens"] + [f"policy/loss_metrics/mm/{k}" for k in (
        "abs_logp_diff_mean", "k3_kl", "ratio_p01", "ratio_p99", "tis_clip_frac", "ess_token", "ess_seq",
        "tis_loss_rel_change", "tis_weight_abs_dev")]
PAT = re.compile(r"'(%s)': '?([-0-9.eE+]+)'?" % "|".join(re.escape(k) for k in KEYS))


def parse(path):
    txt = re.sub(r"\x1b\[[0-9;]*m", "", open(path, errors="replace").read())
    start = re.search(r"Resuming from global_step: (\d+)", txt)
    first = int(start.group(1)) + 1 if start else 1
    seqs = {}
    for k, v in PAT.findall(txt):
        seqs.setdefault(k, []).append(float(v))
    # metrics are printed once in the step summary dict and sometimes again in a pretty-printed copy: dedupe pairs
    n = len(seqs.get("timing/step", []))
    rows = []
    for i in range(n):
        row = {"global_step": first + i, "log": path.rsplit("/", 1)[-1]}
        for k, vs in seqs.items():
            per = len(vs) // n if n else 0
            if per and len(vs) % n == 0:
                row[k] = vs[i * per]
        rows.append(row)
    return rows


def main():
    args, out = sys.argv[1:], None
    if "--csv" in args:
        out = args[args.index("--csv") + 1]
        args = args[: args.index("--csv")]
    rows = [r for p in args for r in parse(p)]
    cols = ["global_step"] + [k for k in KEYS if any(k in r for r in rows)]
    print(" | ".join(c.split("/")[-1][:14] for c in cols))
    for r in rows:
        print(" | ".join(f"{r.get(c, ''):.4g}" if isinstance(r.get(c), float) else str(r.get(c, "")) for c in cols))
    if out:
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["log"] + cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
