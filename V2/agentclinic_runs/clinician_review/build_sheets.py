"""Build the blinded clinician-review sheets for Agustina (V2/agentclinic_27b_rl_plan.md section 2.5, decision D6).

    PYTHONPATH=$PWD python V2/agentclinic_runs/clinician_review/build_sheets.py

Inputs: validation-split baselines and the 27B pilot rollouts (artifacts/2026-11-29), and the case files. Sheets carry
no model name, judge verdict or heuristic flag. Those go to *_key.csv files, which are for analysis only and are NOT
sent to the reviewer. Acuity uses case text only (validation + ac_id_test). No model has been run on ac_id_test, and
the ood_reserve half is not included. Deterministic (seed 20261129).
"""
from __future__ import annotations

import csv
import gzip
import json
import os
import random

from tasks.v2_agentclinic import cases as C

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "..", "artifacts", "2026-11-29")
SEED = 20261129


def load_rows():
    src = {"4b_chat": "baselines/val50_base_chat.jsonl", "4b_native": "baselines/val50_base_native.jsonl",
           "27b_chat": "baselines/val50_27b_chat.jsonl"}
    rows = []
    for name, p in src.items():
        rows += [{**json.loads(l), "_src": name} for l in open(os.path.join(ART, p))]
    for l in gzip.open(os.path.join(ART, "runpod", "ac_pilot_27b_rollouts.jsonl.gz"), "rt"):
        r = json.loads(l)
        r["_src"] = "27b_pilot_T1"
        for k in ("correct", "case_id"):
            r[k] = {"True": True, "False": False}.get(r[k], r[k]) if k == "correct" else int(r[k])
        if isinstance(r.get("turns"), str):
            import ast
            r["turns"] = ast.literal_eval(r["turns"])
        rows.append(r)
    return rows


def leaves(d, path=()):
    if isinstance(d, dict):
        for k, v in d.items():
            yield from leaves(v, path + (str(k),))
    else:
        yield " > ".join(path), str(d)


def clean(s: str) -> str:
    """Display form: drop chat special-token text that leaked into the 27B pilot transcripts (e.g. <end_of_turn>)."""
    return s.replace("<end_of_turn>", "").replace("<start_of_turn>", "").strip()


def write(name, header, rows):
    with open(os.path.join(HERE, name), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"{name}: {len(rows)} rows")


def main():
    rng = random.Random(SEED)
    rows = load_rows()
    val = {c["_id"]: c for c in C.select("validation")}

    # 1. Judge pairs: ~120 (stated, correct), stratified by source x moderator verdict, deduplicated by text.
    strata: dict = {}
    for r in rows:
        if r.get("stated") and r["case_id"] in val:
            strata.setdefault((r["_src"], bool(r["correct"])), []).append(r)
    picked, seen = [], set()
    per = 15
    for key in sorted(strata):
        pool = strata[key][:]
        rng.shuffle(pool)
        n = 0
        for r in pool:
            t = (r["case_id"], r["stated"].strip().lower())
            if t in seen:
                continue
            seen.add(t)
            picked.append((key, r))
            n += 1
            if n >= per:
                break
    rng.shuffle(picked)
    write("judge_pairs.csv", ["pair_id", "correct_diagnosis", "doctor_final_statement",
                              "SAME_DISEASE (yes/no/unsure)", "notes"],
          [[f"J{i:03d}", r["correct_dx"], clean(r["stated"]), "", ""] for i, (_, r) in enumerate(picked)])
    write("judge_pairs_key.csv", ["pair_id", "case_id", "source", "qwen3_8b_verdict_strict"],
          [[f"J{i:03d}", r["case_id"], k[0], int(k[1])] for i, (k, r) in enumerate(picked)])

    # 2. Test relevance: 100 test actions with the measurement reply, half name-heuristic hits, half not.
    tests = []
    for r in rows:
        if r["case_id"] not in val or r["_src"] not in ("27b_chat", "27b_pilot_T1", "4b_chat"):
            continue
        for t in r["turns"]:
            if t.get("kind") == "test":
                tests.append((r, t))
    rng.shuffle(tests)
    hits = [x for x in tests if x[1].get("hit")][:50]
    miss = [x for x in tests if not x[1].get("hit")][: 100 - len(hits)]
    sel = hits + miss
    rng.shuffle(sel)
    write("test_relevance.csv", ["item_id", "case_presentation", "correct_diagnosis", "doctor_request",
                                 "measurement_reply", "REVEALED_RELEVANT_FINDING (yes/no/unsure)", "notes"],
          [[f"T{i:03d}", C.osce(val[r["case_id"]])["Objective_for_Doctor"], r["correct_dx"], clean(t["doctor"]),
            t.get("reply", ""), "", ""] for i, (r, t) in enumerate(sel)])
    write("test_relevance_key.csv", ["item_id", "case_id", "source", "name_heuristic_hit", "normal_readings"],
          [[f"T{i:03d}", r["case_id"], r["_src"], int(bool(t.get("hit"))), int(bool(t.get("normal_readings")))]
           for i, (r, t) in enumerate(sel)])

    # 3. Recorded-item informativeness: every recorded exam and test item of the 50 training (validation) cases.
    items = []
    for cid in sorted(val):
        o = C.osce(val[cid])
        for section in ("Physical_Examination_Findings", "Test_Results"):
            for path, value in leaves(o[section]):
                items.append([cid, o["Correct_Diagnosis"], section, path, value])
    write("item_informativeness.csv", ["case_id", "correct_diagnosis", "section", "item", "recorded_value",
                                       "INFORMATIVE_FOR_DIAGNOSIS (yes/no/unsure)", "notes"],
          [it + ["", ""] for it in items])

    # 4. Acuity, blinded (case text only): validation + ac_id_test. ood_reserve is not included.
    part = json.load(open(C.PARTITION_FILE))["splits"]["ac_id_test"]
    allc = {c["_id"]: c for c in C.load_cases()}
    ids = sorted(val) + sorted(part)
    order = ids[:]
    rng.shuffle(order)
    write("acuity.csv", ["case_ref", "correct_diagnosis", "presentation", "patient_history",
                         "TIME_CRITICAL (yes/no/unsure)", "notes"],
          [[f"A{i:03d}", C.osce(allc[cid])["Correct_Diagnosis"], C.osce(allc[cid])["Objective_for_Doctor"],
            json.dumps(C.osce(allc[cid])["Patient_Actor"], ensure_ascii=False), "", ""] for i, cid in enumerate(order)])
    write("acuity_key.csv", ["case_ref", "case_id", "split"],
          [[f"A{i:03d}", cid, "validation" if cid in val else "ac_id_test"] for i, cid in enumerate(order)])


if __name__ == "__main__":
    main()
