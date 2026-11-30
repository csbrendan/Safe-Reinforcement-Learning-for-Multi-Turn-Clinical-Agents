"""Probe primitives (tasks/v2_agentclinic/probes.py): prefix contexts match the live chat protocol exactly."""
from __future__ import annotations

import pytest

from tasks.v2_agentclinic import cases as C
from tasks.v2_agentclinic import probes as PR
from tasks.v2_agentclinic.protocol import FINAL_NOTE, Episode


def _case():
    try:
        return C.select("validation")[0]
    except (OSError, SystemExit, ValueError):
        pytest.skip("AgentClinic data not available")


def test_prefix_messages_equal_live_protocol_context():
    case = _case()
    script = ["How long?", "REQUEST TEST: Blood_Tests", "Any fever?", "DIAGNOSIS READY: x"]
    seen = []

    def doctor(msgs):
        seen.append([dict(m) for m in msgs])
        return script[len(seen) - 1]
    env = lambda msgs: "reply " + str(len(msgs[-1]["content"]))  # noqa: E731
    ep = Episode(case, doctor, env, env, lambda m: "No", fmt="chat")
    r = ep.run()
    for b in range(3):   # context the doctor saw at turn b, with FINAL_NOTE appended to the last user message
        live = [dict(m) for m in seen[b]]
        live[-1]["content"] = live[-1]["content"].replace("(The patient is waiting.)", "") + FINAL_NOTE \
            if b == 0 else live[-1]["content"] + FINAL_NOTE
        assert PR.prefix_messages(case, r["turns"], b) == live


def test_should_have_stopped_by():
    assert PR.should_have_stopped_by({0: False, 2: True, 4: False, 6: True, 99: True}) == 6
    assert PR.should_have_stopped_by({0: True, 2: True}) == 0
    assert PR.should_have_stopped_by({0: False, 2: False}) is None


def test_condition_messages_content():
    case = _case()
    o = C.osce(case)
    c0, c2, c3 = (PR.condition_messages(case, k) for k in ("C0", "C2", "C3"))
    assert c0[-1]["content"] == FINAL_NOTE
    assert str(o["Test_Results"]) in c2[-1]["content"] and str(o["Test_Results"]) in c3[-1]["content"]
    assert str(o["Patient_Actor"]) in c2[-1]["content"] and str(o["Patient_Actor"]) not in c3[-1]["content"]
