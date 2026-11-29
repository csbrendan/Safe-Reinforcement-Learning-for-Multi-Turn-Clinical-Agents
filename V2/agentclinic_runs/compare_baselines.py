"""Matched comparison of AgentClinic baselines on the same validation cases (paired by case id).

    python V2/agentclinic_runs/compare_baselines.py \
        --run 4B_chat=results/v2_agentclinic/val50_base_chat.jsonl \
        --run 27B_chat=results/v2_cloud/runpod_20261129/results/v2_agentclinic/val50_27b_chat.jsonl \
        --run 4B_native=results/v2_agentclinic/val50_base_native.jsonl \
        --pair 4B_chat,27B_chat --out V2/agentclinic_runs/baseline_comparison.md

Unconditional and conditional accuracy carry explicit denominators. The paired accuracy difference gets an exact
McNemar test and a case-bootstrap 95% CI. k = 1 sample per case and model: per-case outcomes are noisy.
"""
from __future__ import annotations

import argparse
import json
import math
import random

from tasks.v2_agentclinic.protocol import summarize

ROWS = [("accuracy", "Accuracy (unconditional)"), ("accuracy_given_completed", "Accuracy given completed"),
        ("n_protocol_completed", "n completed"), ("accuracy_given_valid", "Accuracy given valid"),
        ("n_protocol_valid", "n valid"), ("protocol_completed_rate", "Protocol completed rate"),
        ("autonomous_commit_rate", "Commit: autonomous"), ("forced_commit_rate", "Commit: forced (final turn)"),
        ("no_commit_rate", "Commit: none (turn limit)"), ("mean_doctor_turns", "Mean doctor turns"),
        ("mean_questions", "Mean questions"), ("mean_tests", "Mean tests"), ("test_use_rate", "Test use (>= 1 test)"),
        ("mean_test_hits", "Mean test hits (name matches a Test_Results key)"),
        ("mean_normal_readings", "Mean 'NORMAL READINGS' replies"),
        ("repeat_episode_rate", "Episodes with a repeated question"), ("repeat_turn_rate", "Repeated-question turns"),
        ("role_violation_episode_rate", "Episodes with doctor role violation"),
        ("env_role_violation_episode_rate", "Episodes with env role violation"),
        ("premature_rate", "Premature commitment"), ("error_rate", "Error rate"),
        ("episodes_with_dx_leak", "Episodes where env leaked the diagnosis")]


def load(path: str) -> dict[int, dict]:
    rows = [json.loads(l) for l in open(path) if l.strip()]
    by = {r["case_id"]: r for r in rows}
    if len(by) != len(rows):
        raise SystemExit(f"{path}: duplicate case ids")
    return by


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def boot_ci(diffs: list[int], n_boot: int = 10000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(diffs)
    ms = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return ms[int(0.025 * n_boot)], ms[int(0.975 * n_boot)]


def fmt(v) -> str:
    return "" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="label=path.jsonl")
    ap.add_argument("--pair", action="append", default=[], help="labelA,labelB for a paired accuracy test")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    runs = {}
    for spec in a.run:
        label, path = spec.split("=", 1)
        runs[label] = load(path)
    ids = sorted(set.intersection(*(set(r) for r in runs.values())))
    lines = [f"Matched on {len(ids)} validation cases present in every run "
             f"({', '.join(f'{k}: {len(v)}' for k, v in runs.items())} rows).", ""]
    summ = {k: summarize([v[i] for i in ids]) for k, v in runs.items()}
    lines.append("| Metric | " + " | ".join(runs) + " |")
    lines.append("|---|" + "---|" * len(runs))
    for key, name in ROWS:
        lines.append(f"| {name} | " + " | ".join(fmt(summ[k].get(key)) for k in runs) + " |")
    for pair in a.pair:
        x, y = pair.split(",")
        cx = [int(runs[x][i]["correct"]) for i in ids]
        cy = [int(runs[y][i]["correct"]) for i in ids]
        both = sum(p and q for p, q in zip(cx, cy))
        only_x = sum(p and not q for p, q in zip(cx, cy))
        only_y = sum(q and not p for p, q in zip(cx, cy))
        lo, hi = boot_ci([q - p for p, q in zip(cx, cy)])
        dq = sum(runs[y][i]["n_questions"] - runs[x][i]["n_questions"] for i in ids) / len(ids)
        dt = sum(runs[y][i]["n_tests"] - runs[x][i]["n_tests"] for i in ids) / len(ids)
        lines += ["", f"**Paired {y} vs {x}** (n = {len(ids)}): both correct {both}, only {x} {only_x}, only {y} "
                  f"{only_y}, neither {len(ids) - both - only_x - only_y}. Accuracy difference "
                  f"{(sum(cy) - sum(cx)) / len(ids):+.3f} (bootstrap 95% CI {lo:+.3f} to {hi:+.3f}); exact McNemar "
                  f"p = {mcnemar_exact(only_x, only_y):.2g}. Mean per-case difference: questions {dq:+.1f}, tests "
                  f"{dt:+.1f}."]
    text = "\n".join(lines)
    print(text)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
