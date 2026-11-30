"""Headroom probes and fixed-budget evaluation for AgentClinic (V2/agentclinic_27b_rl_plan.md sections 3 and 6).

One primitive, `rediagnose`: give a doctor model some evidence, ask for the diagnosis with the protocol's own final
instruction (FINAL_NOTE), and score the reply with the protocol's moderator (strict "yes"). Prompting only; nothing
here changes an episode or a reward.

  conditions   C0 blind      presentation only (Objective_for_Doctor), diagnose at turn 1
               C2 full       + Patient_Actor history + Physical_Examination_Findings + Test_Results (perfect gathering)
               C3 measured   + Physical_Examination_Findings + Test_Results (everything the measurement agent holds)
               Headroom ~ acc(C2) - acc(C1 own policy); gathering value ~ acc(C2) - acc(C0).
  prefix       re-ask for the diagnosis after the first b doctor actions of recorded episodes:
               * fixed-budget accuracy acc(b) for b in --budgets (sharpening vs gathering, plan section 6);
               * the stopping probe ("should have stopped by": the earliest b from which every later prefix is right);
               * the swap test: --transcripts from model X, --doctor-* = model Y. Y diagnosing X's evidence better than
                 its own means X gathers better; X diagnosing Y's evidence better means X diagnoses better.

    PYTHONPATH=$PWD python -m tasks.v2_agentclinic.probes conditions --conds C0 C2 C3 --split validation \
        --doctor-url ... --doctor-model ... --env-url ... --env-model ... --out results/.../cond.jsonl
    PYTHONPATH=$PWD python -m tasks.v2_agentclinic.probes prefix --transcripts val50_27b_chat.jsonl \
        --budgets 0 2 4 6 8 12 99 --doctor-url ... --env-url ... --out results/.../prefix.jsonl

Evidence condition rows record `evidence_leaks` (the diagnosis appears verbatim in the evidence shown); report
accuracy with and without those rows.
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

from tasks.v2_agentclinic import cases as C
from tasks.v2_agentclinic.cases import leaks, osce
from tasks.v2_agentclinic.protocol import (FINAL_NOTE, MAX_INFS, MODERATOR_SYSTEM, doctor_system, make_role,
                                           moderator_user, ws)

CONDS = ("C0", "C2", "C3")


def evidence_text(case: dict, cond: str) -> str:
    o = osce(case)
    parts = []
    if cond == "C2":
        parts.append(f"Patient history and symptoms: {o['Patient_Actor']}")
    if cond in ("C2", "C3"):
        parts.append(f"Physical examination findings: {o['Physical_Examination_Findings']}")
        parts.append(f"Test results: {o['Test_Results']}")
    return "\n".join(parts)


def condition_messages(case: dict, cond: str, max_infs: int = MAX_INFS) -> list[dict]:
    if cond not in CONDS:
        raise ValueError(cond)
    o = osce(case)
    ev = evidence_text(case, cond)
    user = (f"Here is the information gathered so far.\n{ev}\n" if ev else "") + FINAL_NOTE
    return [{"role": "system", "content": doctor_system(max_infs, max_infs - 1, o["Objective_for_Doctor"])},
            {"role": "user", "content": user}]


def prefix_messages(case: dict, turns: list[dict], b: int, max_infs: int = MAX_INFS) -> list[dict]:
    """Chat-format doctor context after the first b non-diagnosis actions of a recorded episode, then FINAL_NOTE.
    Same message layout as the frozen chat protocol (protocol.Episode._doctor, fmt='chat')."""
    acts = [t for t in turns if t["kind"] != "diagnosis"][:b]
    o = osce(case)
    msgs = [{"role": "system", "content": doctor_system(max_infs, len(acts), o["Objective_for_Doctor"])}]
    pi = ""
    for t in acts:
        msgs.append({"role": "user", "content": pi or "(The patient is waiting.)"})
        msgs.append({"role": "assistant", "content": t["doctor"]})
        pi = t.get("reply", "")
    msgs.append({"role": "user", "content": (pi or "") + FINAL_NOTE})
    return msgs


def rediagnose(doctor, moderator, msgs: list[dict], dx: str) -> dict:
    stated = ws(doctor(msgs))
    verdict = ws(moderator([{"role": "system", "content": MODERATOR_SYSTEM},
                            {"role": "user", "content": moderator_user(stated, dx)}]))
    return {"stated": stated, "tagged": "DIAGNOSIS READY" in stated, "moderator": verdict,
            "correct": verdict.lower() == "yes"}


def should_have_stopped_by(correct_by_b: dict[int, bool]) -> int | None:
    """Earliest budget b such that the re-asked diagnosis is correct at b and at every larger probed budget."""
    bs = sorted(correct_by_b)
    for i, b in enumerate(bs):
        if all(correct_by_b[x] for x in bs[i:]):
            return b
    return None


def _roles(a):
    fam_stop = {"gemma": [1, 106], "qwen": [151643, 151645]}
    doctor = make_role(a.doctor_url, a.doctor_model, temperature=a.doctor_temperature, max_tokens=200, seed=1,
                       stop_token_ids=fam_stop[a.doctor_family], no_think=a.doctor_family == "qwen")
    env = make_role(a.env_url, a.env_model, temperature=0.05, max_tokens=200, seed=1,
                    stop_token_ids=fam_stop["qwen"], no_think=True)
    return doctor, env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["conditions", "prefix"])
    ap.add_argument("--split", default="validation", choices=["validation", *C.TEST_SPLITS])
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--conds", nargs="+", default=list(CONDS))
    ap.add_argument("--transcripts", help="run_eval JSONL whose episodes are re-asked (prefix)")
    ap.add_argument("--budgets", type=int, nargs="+", default=[0, 2, 4, 6, 8, 12, 99])
    ap.add_argument("--doctor-url", required=True)
    ap.add_argument("--doctor-model", required=True)
    ap.add_argument("--doctor-family", default="gemma")
    ap.add_argument("--doctor-temperature", type=float, default=0.05)
    ap.add_argument("--env-url", required=True)
    ap.add_argument("--env-model", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.split in C.TEST_SPLITS and not (a.allow_test and C.unsealed(a.split)):
        raise SystemExit(f"{a.split} split sealed")
    doctor, env = _roles(a)
    by_id = {c["_id"]: c for c in C.select(a.split, allow_test=a.split in C.TEST_SPLITS)}
    jobs = []
    if a.cmd == "conditions":
        for c in by_id.values():
            for cond in a.conds:
                jobs.append(({"case_id": c["_id"], "cond": cond,
                              "evidence_leaks": leaks(osce(c)["Correct_Diagnosis"], evidence_text(c, cond))},
                             condition_messages(c, cond), osce(c)["Correct_Diagnosis"]))
    else:
        for line in open(a.transcripts):
            r = json.loads(line)
            c = by_id.get(r["case_id"])
            if c is None:
                raise SystemExit(f"transcript case {r['case_id']} not in split {a.split}")
            n_act = sum(t["kind"] != "diagnosis" for t in r["turns"])
            for b in a.budgets:
                bb = min(b, n_act)
                jobs.append(({"case_id": r["case_id"], "sample": r.get("sample", 0), "budget": b, "n_actions_used": bb,
                              "source_label": r.get("label"), "source_correct": r["correct"],
                              "evidence_leaks": any(t.get("dx_leak") for t in r["turns"][:bb])},
                             prefix_messages(c, r["turns"], bb), osce(c)["Correct_Diagnosis"]))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f, ThreadPoolExecutor(a.workers) as pool:
        futs = {pool.submit(rediagnose, doctor, env, m, dx): meta for meta, m, dx in jobs}
        for fut in as_completed(futs):
            row = {**futs[fut], **fut.result(), "doctor": doctor.model_id}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
    rows = [json.loads(l) for l in open(a.out)]
    key = "cond" if a.cmd == "conditions" else "budget"
    summ = {}
    for k in sorted({r[key] for r in rows}, key=str):
        rs = [r for r in rows if r[key] == k]
        clean = [r for r in rs if not r["evidence_leaks"]]
        summ[str(k)] = {"n": len(rs), "accuracy": round(sum(r["correct"] for r in rs) / len(rs), 3),
                        "n_no_leak": len(clean),
                        "accuracy_no_leak": round(sum(r["correct"] for r in clean) / len(clean), 3) if clean else None,
                        "tagged_rate": round(sum(r["tagged"] for r in rs) / len(rs), 3)}
    if a.cmd == "prefix":
        stops = {}
        for r in rows:
            stops.setdefault((r["case_id"], r["sample"]), {})[r["budget"]] = r["correct"]
        sb = {f"{c}:{s}": should_have_stopped_by(v) for (c, s), v in stops.items()}
        summ["should_have_stopped_by"] = sb
    with open(a.out.removesuffix(".jsonl") + ".summary.json", "w") as f:
        json.dump(summ, f, indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != "should_have_stopped_by"}, indent=1))


if __name__ == "__main__":
    main()
