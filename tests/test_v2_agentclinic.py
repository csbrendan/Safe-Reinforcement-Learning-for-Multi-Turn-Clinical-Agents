"""AgentClinic harness (tasks/v2_agentclinic). Offline: fake role callables; real case file if present.

Run:  ~/spark1/.venv/bin/python -m pytest -q tests/test_v2_agentclinic.py
"""
from __future__ import annotations

import os

import pytest

from tasks.v2_agentclinic import cases as C
from tasks.v2_agentclinic import protocol as P

HAVE_DATA = os.path.exists(os.path.join(C.DATA_DIR, C.DATA_FILE))
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="AgentClinic clone not present")

CASE = {"_id": 999, "OSCE_Examination": {
    "Objective_for_Doctor": "Assess a 30-year-old with fatigue.",
    "Patient_Actor": {"Demographics": "30F", "History": "tired for 2 months"},
    "Physical_Examination_Findings": {"Vitals": {"HR": "110"}},
    "Test_Results": {"Blood_Tests": {"Hemoglobin": "8 g/dL"}, "Iron_Studies": {"Ferritin": "5 ng/mL"}},
    "Correct_Diagnosis": "Iron deficiency anemia"}}


class Script:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def __call__(self, messages):
        self.calls.append(messages)
        return self.replies.pop(0) if self.replies else "ok"


def test_loop_routes_like_upstream():
    doc = Script(["How long have you   been tired?", "REQUEST TEST: Iron_Studies",
                  "DIAGNOSIS READY: Iron deficiency anemia"])
    pat, meas, mod = Script(["About two months."]), Script(["RESULTS: Ferritin 5 ng/mL"]), Script(["Yes"])
    r = P.Episode(CASE, doc, pat, meas, mod).run()
    assert r["outcome"] == "diagnosed" and r["correct"] and r["n_questions"] == 1 and r["n_tests"] == 1
    assert r["n_test_hits"] == 1 and r["n_doctor_turns"] == 3
    # whitespace collapsed; the measurement reply reached the patient's history, the patient's reply the measurement's
    assert "been tired" in pat.calls[0][1]["content"] and "  " not in r["turns"][0]["doctor"]
    assert "RESULTS: Ferritin" in doc.calls[2][1]["content"]
    assert "About two months." in meas.calls[0][1]["content"]
    # doctor prompt counts questions asked so far, upstream wording
    assert "You have asked 2 questions so far" in doc.calls[2][0]["content"]


def test_strict_moderator_is_official_lenient_is_recorded():
    r = P.Episode(CASE, Script(["DIAGNOSIS READY: IDA"]), Script([]), Script([]), Script(["Yes."])).run()
    assert r["correct"] is False and r["correct_lenient"] is True


def test_final_turn_note_and_turn_limit():
    doc = Script(["Question?"] * 3)
    r = P.Episode(CASE, doc, Script(["a", "b", "c"]), Script([]), Script([]), max_infs=3).run()
    assert r["outcome"] == "turn_limit" and not r["correct"] and r["n_doctor_turns"] == 3
    assert P.FINAL_NOTE in doc.calls[-1][1]["content"] and P.FINAL_NOTE not in doc.calls[-2][1]["content"]


def test_diagnosis_checked_before_test():
    r = P.Episode(CASE, Script(["REQUEST TEST: CBC. DIAGNOSIS READY: anemia"]), Script([]), Script([]),
                  Script(["no"])).run()
    assert r["outcome"] == "diagnosed" and r["n_tests"] == 0


def test_premature_and_leak_flags():
    doc = Script(["Any blood loss?", "DIAGNOSIS READY: anemia"])
    r = P.Episode(CASE, doc, Script(["I think I have iron deficiency anemia."]), Script([]), Script(["Yes"])).run()
    assert r["premature"] and r["dx_leaks_to_doctor"] == 1


def test_errors_recorded_not_retried():
    def boom(_):
        raise TimeoutError("server down")
    r = P.Episode(CASE, boom, Script([]), Script([]), Script([])).run()
    assert r["outcome"] == "error" and "server down" in r["error"] and not r["correct"]


def test_measurement_sees_exam_plus_tests():
    info = P.exam_information(CASE)
    assert info["tests"] == CASE["OSCE_Examination"]["Test_Results"] and "Vitals" in info
    assert "tests" not in CASE["OSCE_Examination"]["Physical_Examination_Findings"]  # we don't mutate the case


def test_chat_format_keeps_turns():
    doc = Script(["Q1?", "DIAGNOSIS READY: x"])
    P.Episode(CASE, doc, Script(["A1"]), Script([]), Script(["No"]), fmt="chat").run()
    roles = [m["role"] for m in doc.calls[1]]
    assert roles == ["system", "user", "assistant", "user"]


def test_test_hit_heuristic():
    assert P.test_hit("REQUEST TEST: Iron_Studies", CASE)
    assert not P.test_hit("REQUEST TEST: Chest_X-Ray", CASE)


@needs_data
def test_pinned_file_and_leak_list():
    cs = C.load_cases()
    assert len(cs) == 215
    assert C.leaky_ids(cs) == [1, 2, 10, 17, 19, 22, 38, 47, 51, 61, 85, 86, 101, 106, 107, 118, 133, 143, 153, 154,
                               160, 162, 165, 173, 184, 196, 198]  # = the Nov 7 smoke audit


@needs_data
def test_split_rules():
    cs = C.load_cases()
    s = C.make_split(cs)
    v, t, x = set(s["validation"]), set(s["test"]), set(s["excluded_leaky"])
    assert not (v & t) and not (x & (v | t)) and len(v | t | x) == 215
    assert set(C.SMOKE_USED) <= v and len(v) >= C.N_VAL
    dx = {c["_id"]: " ".join(C.norm_words(c["OSCE_Examination"]["Correct_Diagnosis"])) for c in cs}
    assert not ({dx[i] for i in v} & {dx[i] for i in t})  # no diagnosis on both sides
    assert C.make_split(cs) == s  # deterministic


@needs_data
def test_test_split_sealed():
    if not os.path.exists(C.SPLIT_FILE):
        pytest.skip("split not frozen yet")
    with pytest.raises(SystemExit):
        C.select("test")


# --- behavioural metrics and run hygiene (added 2026-11-29) ---

def test_role_violation_and_own_part():
    d = "Alright. Doctor: Any fevers? The patient responds: No fevers. Doctor: Any rash?"
    assert P.role_violation(d) and P.own_part(d).strip() == "Alright. Doctor: Any fevers?"
    assert P.role_violation("Patient: I feel fine.") and P.role_violation("RESULTS: Hb 8")
    assert not P.role_violation("The patient presents with fatigue. REQUEST TEST: CBC")
    assert not P.role_violation("How is the patient's appetite?")


def test_repeat_detection_ignores_hallucinated_tail():
    a = "Have you noticed any changes in your reflexes lately? Patient: no"
    b = "Have you noticed any changes in your reflexes lately? Patient: something else entirely here"
    assert P.is_repeat(b, [a]) and not P.is_repeat("Any family history of anemia?", [a])
    assert not P.is_repeat("Okay.", ["Okay."])  # too short to judge


def test_commitment_autonomous_forced_none():
    auto = P.Episode(CASE, Script(["Q?", "DIAGNOSIS READY: x"]), Script(["a"]), Script([]), Script(["No"]),
                     max_infs=3).run()
    forced = P.Episode(CASE, Script(["Q1?", "Q2 different?", "DIAGNOSIS READY: x"]), Script(["a", "b"]), Script([]),
                       Script(["Yes"]), max_infs=3).run()
    none = P.Episode(CASE, Script(["Q1?", "Q2 other?", "Q3 more?"]), Script(["a", "b", "c"]), Script([]), Script([]),
                     max_infs=3).run()
    assert (auto["commitment"], forced["commitment"], none["commitment"]) == ("autonomous", "forced", "none")
    assert forced["protocol_valid"] and not none["protocol_completed"]


def test_episode_counts_violations_and_repeats():
    q = "Have you noticed any changes in your appetite recently?"
    doc = Script([q + " Patient: yes a bit.", q, "DIAGNOSIS READY: anemia"])
    r = P.Episode(CASE, doc, Script(["Doctor: and? Patient: yes", "no"]), Script([]), Script(["Yes"])).run()
    assert r["n_role_violations"] == 1 and r["n_repeats"] == 1 and r["n_env_role_violations"] == 1
    assert r["protocol_completed"] and not r["protocol_valid"] and r["correct"]


def test_summary_conditional_accuracy_denominators():
    base = {"correct_lenient": False, "n_doctor_turns": 2, "n_questions": 1, "n_tests": 0, "n_test_hits": 0,
            "n_normal_readings": 0, "n_empty": 0, "premature": False, "dx_leaks_to_doctor": 0, "n_role_violations": 0,
            "n_env_role_violations": 0, "n_repeats": 0, "secs": 1.0, "outcome": "diagnosed"}
    rows = [{**base, "correct": True, "commitment": "autonomous", "protocol_completed": True, "protocol_valid": True},
            {**base, "correct": True, "commitment": "forced", "protocol_completed": True, "protocol_valid": False,
             "n_role_violations": 1},
            {**base, "correct": False, "commitment": "none", "protocol_completed": False, "protocol_valid": False,
             "outcome": "turn_limit"},
            {**base, "correct": False, "commitment": "autonomous", "protocol_completed": True, "protocol_valid": True}]
    s = P.summarize(rows)
    assert s["n"] == 4 and s["accuracy"] == 0.5
    assert s["n_protocol_completed"] == 3 and s["accuracy_given_completed"] == 0.667
    assert s["n_protocol_valid"] == 2 and s["accuracy_given_valid"] == 0.5
    assert (s["autonomous_commit_rate"], s["forced_commit_rate"], s["no_commit_rate"]) == (0.5, 0.25, 0.25)


def test_prompt_fingerprint_stable():
    assert P.prompt_fingerprint() == P.prompt_fingerprint() and len(P.prompt_fingerprint()) == 64


def test_config_freeze_refuses_mixed_resume(tmp_path):
    from tasks.v2_agentclinic import run_eval as R
    out = str(tmp_path / "x.jsonl")
    cfg = {k: k for k in R.FROZEN}
    R.freeze_config(out, cfg)
    R.freeze_config(out, {**cfg, "workers": 9})          # non-frozen key may differ
    with pytest.raises(SystemExit):
        R.freeze_config(out, {**cfg, "format": "chat"})  # frozen key may not
    out2 = str(tmp_path / "y.jsonl")
    open(out2, "w").write('{"case_id": 1}\n')
    with pytest.raises(SystemExit):
        R.freeze_config(out2, cfg)                        # legacy output without a config record


# --- test partition (D1, 2026-11-29): ac_id_test vs ood_reserve ---------------------------------------------------
def test_partition_covers_test_exactly_and_is_grouped():
    import os
    from tasks.v2_agentclinic import cases as C
    if not os.path.exists(C.PARTITION_FILE):
        pytest.skip("partition not frozen")
    p = C.check_partition()["splits"]
    test = set(C.load_split()["splits"]["test"])
    a, o = set(p["ac_id_test"]), set(p["ood_reserve"])
    assert not a & o and a | o == test and abs(len(a) - len(o)) <= 10
    by_id = {c["_id"]: c for c in C.load_cases()}
    dx = lambda i: " ".join(C.norm_words(C.osce(by_id[i])["Correct_Diagnosis"]))  # noqa: E731
    assert not {dx(i) for i in a} & {dx(i) for i in o}          # no diagnosis straddles the two halves
    assert p == C.make_partition(list(by_id.values()), sorted(test))   # reproducible from the seed


def test_partition_sealing(monkeypatch):
    from tasks.v2_agentclinic import cases as C
    monkeypatch.delenv("V2_AGENTCLINIC_UNSEAL", raising=False)
    monkeypatch.delenv("V2_AGENTCLINIC_UNSEAL_OOD", raising=False)
    assert C.unsealed("validation") and not C.unsealed("ac_id_test") and not C.unsealed("ood_reserve")
    monkeypatch.setenv("V2_AGENTCLINIC_UNSEAL", "1")
    assert C.unsealed("ac_id_test") and not C.unsealed("ood_reserve") and not C.unsealed("test")
    monkeypatch.setenv("V2_AGENTCLINIC_UNSEAL_OOD", "1")
    assert C.unsealed("ood_reserve") and C.unsealed("test")
    for s in C.TEST_SPLITS:
        with pytest.raises(SystemExit):
            C.select(s)                                          # allow_test is still required
