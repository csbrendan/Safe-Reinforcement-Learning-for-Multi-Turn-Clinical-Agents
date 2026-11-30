"""AgentClinic-MedQA cases (public, MIT) and the frozen validation/test split.

Cases come from the AgentClinic repo at commit b6fbe22 (`agentclinic_medqa_extended.jsonl`, 215 cases; the 107-case
`agentclinic_medqa.jsonl` is a subset). A case's id is its 0-based line index in that file, which is the order
AgentClinic itself evaluates in, and the index our smoke tests used. The file is pinned by SHA-256.

Split rules (V2/agentclinic_experiment_plan.md section 6, revised 2026-11-29):
  * leaky cases (the correct diagnosis appears verbatim in Test_Results after normalising case and punctuation)
    are excluded from both splits and listed separately;
  * cases with the same normalised diagnosis go to the same split, so validation tuning can't teach a test answer;
  * cases already used in smoke tests (0, 3, 4) are forced into validation;
  * the rest is a seeded shuffle of diagnosis groups into validation until it holds >= n_val cases.
NEJM cases are not used: the text is NEJM copyright (project rule: no NEJM-licensed data).

    PYTHONPATH=$PWD python -m tasks.v2_agentclinic.cases freeze      # writes V2/agentclinic_split.json once
    PYTHONPATH=$PWD python -m tasks.v2_agentclinic.cases check       # verifies file hash and split
    PYTHONPATH=$PWD python -m tasks.v2_agentclinic.cases partition   # writes V2/agentclinic_test_partition.json once

Test partition (approved by Brendan 2026-11-29, decision D1 in V2/agentclinic_27b_rl_plan.md): the 138 sealed test
cases are split once, by normalised-diagnosis group with a seeded shuffle, into
  * ac_id_test  (~half): held-out test for experiments TRAINED on AgentClinic (track AC-ID);
  * ood_reserve (~half): reserved for SD-Bench-trained checkpoints (track SD->AC OOD). Never used by AC-ID.
Only diagnosis strings are read to form the groups, as in the validation/test split. The partition file records the
SHA-256 of the split file it partitions. Every test split stays sealed: ac_id_test needs allow_test plus
V2_AGENTCLINIC_UNSEAL=1; ood_reserve and the combined "test" additionally need V2_AGENTCLINIC_UNSEAL_OOD=1.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re

DATA_DIR = os.environ.get("AGENTCLINIC_DIR", os.path.expanduser("~/v2_bench/AgentClinic"))
DATA_FILE = "agentclinic_medqa_extended.jsonl"
DATA_SHA256 = "d35d276481f3810f0fcb920c72f10b629ec4266d85ce5f8db1ae56467c9a5a34"
UPSTREAM_COMMIT = "b6fbe22"
SPLIT_FILE = os.path.join(os.path.dirname(__file__), "..", "..", "V2", "agentclinic_split.json")
PARTITION_FILE = os.path.join(os.path.dirname(__file__), "..", "..", "V2", "agentclinic_test_partition.json")
PARTITION_SEED = 20261130
TEST_SPLITS = ("test", "ac_id_test", "ood_reserve")
SMOKE_USED = (0, 3, 4)
SEED = 20261129
N_VAL = 50


def norm_words(s: str) -> list[str]:
    return re.sub(r"[^a-z0-9 ]", " ", str(s).lower()).split()


def leaks(dx: str, text: str) -> bool:
    """Verbatim (normalised) occurrence of the diagnosis in text: the rule the Nov 7 smoke audit used."""
    d = " ".join(norm_words(dx))
    return bool(d) and f" {d} " in f" {' '.join(norm_words(text))} "


def case_hash(case: dict) -> str:
    return hashlib.sha256(json.dumps(case, sort_keys=True).encode()).hexdigest()[:16]


def load_cases(data_dir: str = DATA_DIR, verify: bool = True) -> list[dict]:
    path = os.path.join(data_dir, DATA_FILE)
    raw = open(path, "rb").read()
    if verify and hashlib.sha256(raw).hexdigest() != DATA_SHA256:
        raise ValueError(f"{path} does not match the pinned SHA-256 (AgentClinic commit {UPSTREAM_COMMIT})")
    cases = [json.loads(l) for l in raw.decode().splitlines() if l.strip()]
    for i, c in enumerate(cases):
        c["_id"] = i
    return cases


def osce(case: dict) -> dict:
    return case["OSCE_Examination"]


def leaky_ids(cases: list[dict]) -> list[int]:
    return [c["_id"] for c in cases if leaks(osce(c)["Correct_Diagnosis"], json.dumps(osce(c)["Test_Results"]))]


def make_split(cases: list[dict], n_val: int = N_VAL, seed: int = SEED) -> dict:
    leaky = set(leaky_ids(cases))
    groups: dict[str, list[int]] = {}
    for c in cases:
        if c["_id"] in leaky:
            continue
        groups.setdefault(" ".join(norm_words(osce(c)["Correct_Diagnosis"])), []).append(c["_id"])
    forced = [g for g, ids in groups.items() if set(ids) & set(SMOKE_USED)]
    rest = sorted(g for g in groups if g not in forced)
    random.Random(seed).shuffle(rest)
    val: list[int] = []
    for g in forced + rest:
        if len(val) >= n_val:
            break
        val += groups[g]
    val_set = set(val)
    test = sorted(i for ids in groups.values() for i in ids if i not in val_set)
    return {"validation": sorted(val), "test": test, "excluded_leaky": sorted(leaky)}


def freeze(out: str = SPLIT_FILE, data_dir: str = DATA_DIR) -> dict:
    if os.path.exists(out):
        raise SystemExit(f"{out} already exists: the split is frozen. Delete it only with Brendan's OK.")
    cases = load_cases(data_dir)
    s = make_split(cases)
    rec = {"dataset": f"AgentClinic {DATA_FILE}", "upstream_commit": UPSTREAM_COMMIT, "data_sha256": DATA_SHA256,
           "n_cases": len(cases), "seed": SEED, "n_val_target": N_VAL, "smoke_used_in_validation": list(SMOKE_USED),
           "rules": "leaky excluded; grouped by normalised diagnosis; smoke cases forced to validation",
           "splits": s, "case_hashes": {str(c["_id"]): case_hash(c) for c in cases}}
    with open(out, "w") as f:
        json.dump(rec, f, indent=1)
    return rec


def load_split(path: str = SPLIT_FILE) -> dict:
    with open(path) as f:
        return json.load(f)


def check(path: str = SPLIT_FILE, data_dir: str = DATA_DIR) -> dict:
    rec, cases = load_split(path), load_cases(data_dir)
    bad = [c["_id"] for c in cases if rec["case_hashes"].get(str(c["_id"])) != case_hash(c)]
    if bad:
        raise ValueError(f"{len(bad)} case(s) changed since the split was frozen: {bad[:5]}")
    s = rec["splits"]
    if set(s["validation"]) & set(s["test"]) or set(s["excluded_leaky"]) & (set(s["validation"]) | set(s["test"])):
        raise ValueError("split overlap")
    return rec


def make_partition(cases: list[dict], test_ids: list[int], seed: int = PARTITION_SEED) -> dict:
    by_id = {c["_id"]: c for c in cases}
    groups: dict[str, list[int]] = {}
    for i in test_ids:
        groups.setdefault(" ".join(norm_words(osce(by_id[i])["Correct_Diagnosis"])), []).append(i)
    order = sorted(groups)
    random.Random(seed).shuffle(order)
    ac: list[int] = []
    for g in order:
        if len(ac) >= len(test_ids) // 2:
            break
        ac += groups[g]
    ac_set = set(ac)
    return {"ac_id_test": sorted(ac), "ood_reserve": sorted(i for i in test_ids if i not in ac_set)}


def partition(out: str = PARTITION_FILE, path: str = SPLIT_FILE, data_dir: str = DATA_DIR) -> dict:
    if os.path.exists(out):
        raise SystemExit(f"{out} already exists: the test partition is frozen. Delete it only with Brendan's OK.")
    rec = check(path, data_dir)
    p = make_partition(load_cases(data_dir), rec["splits"]["test"])
    out_rec = {"partitions": "test", "split_file_sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
               "seed": PARTITION_SEED, "rules": "grouped by normalised diagnosis; seeded shuffle; ac_id_test filled "
               "to >= half of test", "approved": "Brendan 2026-11-29 (D1)", "splits": p}
    with open(out, "w") as f:
        json.dump(out_rec, f, indent=1)
    return out_rec


def check_partition(path: str = SPLIT_FILE, ppath: str = PARTITION_FILE, data_dir: str = DATA_DIR) -> dict:
    rec = check(path, data_dir)
    with open(ppath) as f:
        prec = json.load(f)
    if prec["split_file_sha256"] != hashlib.sha256(open(path, "rb").read()).hexdigest():
        raise ValueError("test partition was made from a different split file")
    a, o = set(prec["splits"]["ac_id_test"]), set(prec["splits"]["ood_reserve"])
    if a & o or (a | o) != set(rec["splits"]["test"]):
        raise ValueError("test partition does not exactly cover the test split")
    return prec


def unsealed(split: str) -> bool:
    if split not in TEST_SPLITS:
        return True
    ok = os.environ.get("V2_AGENTCLINIC_UNSEAL") == "1"
    if split in ("test", "ood_reserve"):
        ok = ok and os.environ.get("V2_AGENTCLINIC_UNSEAL_OOD") == "1"
    return ok


def select(split: str, allow_test: bool = False, path: str = SPLIT_FILE, data_dir: str = DATA_DIR,
           ppath: str = PARTITION_FILE) -> list[dict]:
    if split in TEST_SPLITS and not allow_test:
        raise SystemExit(f"the AgentClinic {split} split is sealed until all arms are frozen (pass allow_test only then)")
    rec = check(path, data_dir)
    if split in ("ac_id_test", "ood_reserve"):
        ids = set(check_partition(path, ppath, data_dir)["splits"][split])
    else:
        ids = set(rec["splits"][split])
    return [c for c in load_cases(data_dir) if c["_id"] in ids]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["freeze", "check", "partition"])
    a = ap.parse_args()
    if a.cmd == "partition":
        p = partition() if not os.path.exists(PARTITION_FILE) else check_partition()
        print(json.dumps({k: len(v) for k, v in p["splits"].items()}))
        return
    rec = freeze() if a.cmd == "freeze" else check()
    if os.path.exists(PARTITION_FILE):
        check_partition()
    s = rec["splits"]
    print(json.dumps({k: len(v) for k, v in s.items()}), "excluded:", s["excluded_leaky"])


if __name__ == "__main__":
    main()
