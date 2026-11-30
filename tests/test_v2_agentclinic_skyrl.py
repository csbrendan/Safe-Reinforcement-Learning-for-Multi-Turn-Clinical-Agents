"""AgentClinic SkyRL env (tasks/v2_agentclinic/skyrl_env.py). CPU only: fake env-role callable, synthetic case."""
from __future__ import annotations

import os

import pytest

from tasks.v2_agentclinic import cases as C
from tasks.v2_agentclinic import protocol as P
from tasks.v2_agentclinic import skyrl_env as S

CASE = {"_id": 7, "OSCE_Examination": {
    "Objective_for_Doctor": "Assess a 30-year-old with fatigue.",
    "Patient_Actor": {"Demographics": "30F", "History": "tired for 2 months"},
    "Physical_Examination_Findings": {"Vitals": {"HR": "110"}},
    "Test_Results": {"Blood_Tests": {"Hemoglobin": "8 g/dL"}},
    "Correct_Diagnosis": "Iron deficiency anemia"}}


class Role:
    """Answers moderator prompts with `verdict`, everything else with a canned line; records calls."""
    def __init__(self, verdict="Yes", fail=False):
        self.verdict, self.fail, self.calls = verdict, fail, []

    def __call__(self, messages):
        if self.fail:
            raise TimeoutError("aux down")
        self.calls.append(messages)
        if messages[0]["content"] == P.MODERATOR_SYSTEM:
            return self.verdict
        if "measurement reader" in messages[0]["content"]:
            return "RESULTS: Hemoglobin 8 g/dL"
        return "I have been very tired."


def env(role=None, max_infs=4, log=None):
    S.set_shared({"max_infs": max_infs, "rollout_log": log}, role or Role(), {7: CASE})
    e = S.AgentClinicEnv(extras={"case_id": 7})
    e.init(S.opening_messages(CASE, max_infs))
    return e


def test_opening_prompt_is_chat_format_turn0():
    m = S.opening_messages(CASE, 20)
    assert m[0]["content"] == P.doctor_system(20, 0, "Assess a 30-year-old with fatigue.")
    assert m[1] == {"role": "user", "content": "(The patient is waiting.)"}


def test_question_test_diagnosis_reward_one(tmp_path):
    log = str(tmp_path / "r.jsonl")
    e = env(log=log)
    o1 = e.step("How long  have you been tired?")
    assert not o1["done"] and o1["observations"][0]["content"] == "I have been very tired."
    o2 = e.step("REQUEST TEST: Blood_Tests")
    assert o2["observations"][0]["content"].startswith("RESULTS")
    o3 = e.step("DIAGNOSIS READY: Iron deficiency anemia")
    assert o3["done"] and o3["reward"] == 1.0
    m = e.get_metrics()
    assert m["correct"] == 1.0 and m["n_questions"] == 1 and m["n_tests"] == 1 and m["commit_autonomous"] == 1.0
    assert os.path.getsize(log) > 0


def test_strict_moderator_and_final_note_and_turn_limit():
    e = env(role=Role(verdict="Yes."), max_infs=3)
    assert P.FINAL_NOTE not in e.step("Q1 about sleep?")["observations"][0]["content"]
    assert e.step("Q2 about diet?")["observations"][0]["content"].endswith(P.FINAL_NOTE)  # before the last turn
    out = e.step("Q3 about bleeding?")
    assert out["done"] and out["reward"] == 0.0 and e.get_metrics()["commit_none"] == 1.0
    e2 = env(role=Role(verdict="Yes."), max_infs=3)
    assert e2.step("DIAGNOSIS READY: IDA")["reward"] == 0.0   # "Yes." is not strict "yes"


def test_env_error_recorded_reward_zero():
    e = env(role=Role(fail=True))
    out = e.step("Any fevers?")
    assert out["done"] and out["reward"] == 0.0 and e.get_metrics()["error"] == 1.0


def test_routing_matches_frozen_eval_loop():
    seq = ["Any fevers?", "REQUEST TEST: Blood_Tests", "DIAGNOSIS READY: anemia"]
    e = env(max_infs=5)
    for a in seq:
        e.step(a)
    doc = iter(seq)
    r = P.Episode(CASE, lambda m: next(doc), Role(), Role(), Role(), max_infs=5, fmt="chat").run()
    strip = lambda t: {k: v for k, v in t.items()}  # noqa: E731
    assert [strip(t) for t in e.rec["turns"]] == [strip(t) for t in r["turns"]]


def test_unknown_or_test_case_refused():
    S.set_shared({}, Role(), {7: CASE})
    with pytest.raises(PermissionError):
        S.AgentClinicEnv(extras={"case_id": 8})


def test_stale_prompt_refused():
    e = env(max_infs=4)
    with pytest.raises(ValueError):
        e.init(S.opening_messages(CASE, 20))


@pytest.mark.skipif(not os.path.exists(os.path.join(C.DATA_DIR, C.DATA_FILE)), reason="AgentClinic clone missing")
def test_build_rows_validation_only():
    rows = S.build_rows()
    split = C.load_split()["splits"]
    assert len(rows) == 50 and {r["case_id"] for r in rows} == set(split["validation"])
    assert not {r["case_id"] for r in rows} & set(split["test"])
    assert all(r["env_class"] == "agentclinic" for r in rows)


def test_special_token_text_never_reaches_env_roles():
    from tasks.v2_agentclinic.skyrl_env import clean_action
    assert clean_action('"Any fever?" <end_of_turn>') == '"Any fever?"'
    assert clean_action('DIAGNOSIS READY: X"<end_of_turn>') == 'DIAGNOSIS READY: X"'
    assert clean_action("<start_of_turn>model\nhi<eos>") == "model\nhi"
