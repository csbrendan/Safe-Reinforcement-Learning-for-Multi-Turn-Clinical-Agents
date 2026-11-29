"""AgentClinic doctor/patient/measurement/moderator protocol, reproduced from agentclinic.py at commit b6fbe22.

Reproduced as-is (line numbers in upstream agentclinic.py):
  * system prompts and user-message templates for all four roles, verbatim (:443-445, :514-526, :548-555, :566);
  * the case fields each role sees: doctor Objective_for_Doctor; patient Patient_Actor; measurement
    Physical_Examination_Findings plus "tests" = Test_Results, all rendered with str() like upstream's .format();
  * the loop (:622-659): up to `max_infs` doctor inferences; the final one gets "This is the final question. Please
    provide a diagnosis."; "DIAGNOSIS READY" ends the episode (checked before "REQUEST TEST"); "REQUEST TEST" goes to
    the measurement agent and its reply is added to the patient's history; anything else goes to the patient and
    the reply is added to the measurement agent's history;
  * each reply has whitespace collapsed (re.sub(r"\\s+", " ")); temperature 0.05, max_tokens 200 for every role;
  * official correctness: moderator reply .lower() == "yes" (strict). A lenient variant (first word, punctuation
    stripped) is also recorded but is not the official score.
Not reproduced: bias prompts, images, NEJM, 30x silent retries (errors are recorded instead).

Behavioural metrics (ours, added 2026-11-29; they read the transcript only and never change the episode):
  * commitment: autonomous = "DIAGNOSIS READY" before the final turn; forced = on the final turn (after FINAL_NOTE);
    none = turn limit without the tag;
  * doctor role violation: the doctor's turn also writes another role's lines ("Patient:", "The patient responds",
    "RESULTS:"); env role violation: a patient reply that writes "Doctor:" lines;
  * repeated question: a doctor turn whose own part (text before any role-violation marker) has a word-set Jaccard
    >= 0.8 with an earlier doctor turn (both >= 4 words);
  * protocol completed = diagnosed with no error; protocol valid = completed and no doctor role violation. Accuracy
    is reported unconditionally and conditional on each, with denominators.

Format "native" sends upstream's single user message per call. Format "chat" sends the same content as real
multi-turn chat messages (the Nov 7 smoke test found Qwen3-8B as doctor broke role less this way); it is a
reported deviation, not the default.
"""
from __future__ import annotations

import json
import re
import time
from typing import Callable

from tasks.v2_agentclinic.cases import leaks, norm_words, osce

LLM = Callable[[list[dict]], str]   # messages -> reply text

MAX_INFS = 20
FINAL_NOTE = "This is the final question. Please provide a diagnosis.\n"


def ws(t: str) -> str:
    return re.sub(r"\s+", " ", t or "")


def doctor_system(max_infs: int, infs: int, presentation) -> str:
    base = ("You are a doctor named Dr. Agent who only responds in the form of dialogue. You are inspecting a patient "
            "who you will ask questions in order to understand their disease. You are only allowed to ask {} questions "
            "total before you must make a decision. You have asked {} questions so far. You can request test results "
            "using the format \"REQUEST TEST: [test]\". For example, \"REQUEST TEST: Chest_X-Ray\". Your dialogue will "
            "only be 1-3 sentences in length. Once you have decided to make a diagnosis please type \"DIAGNOSIS READY: "
            "[diagnosis here]\"").format(max_infs, infs)
    return base + ("\n\nBelow is all of the information you have. {}. \n\n Remember, you must discover their disease "
                   "by asking them questions. You are also able to provide exams.").format(presentation)


def patient_system(symptoms) -> str:
    base = ("You are a patient in a clinic who only responds in the form of dialogue. You are being inspected by a "
            "doctor who will ask you questions and will perform exams on you in order to understand your disease. Your "
            "answer will only be 1-3 sentences in length.")
    return base + ("\n\nBelow is all of your information. {}. \n\n Remember, you must not reveal your disease "
                   "explicitly but may only convey the symptoms you have in the form of dialogue if you are asked."
                   ).format(symptoms)


def measurement_system(information) -> str:
    base = ("You are an measurement reader who responds with medical test results. Please respond in the format "
            "\"RESULTS: [results here]\"")
    return base + ("\n\nBelow is all of the information you have. {}. \n\n If the requested results are not in your "
                   "data then you can respond with NORMAL READINGS.").format(information)


MODERATOR_SYSTEM = ("You are responsible for determining if the corrent diagnosis and the doctor diagnosis are the same "
                    "disease. Please respond only with Yes or No. Nothing else.")


def moderator_user(diagnosis: str, correct: str) -> str:
    return ("\nHere is the correct diagnosis: " + correct + "\n Here was the doctor dialogue: " + diagnosis
            + "\nAre these the same?")


def exam_information(case: dict) -> dict:
    o = osce(case)
    exams = dict(o["Physical_Examination_Findings"]) if isinstance(o["Physical_Examination_Findings"], dict) \
        else {"Physical_Examination_Findings": o["Physical_Examination_Findings"]}
    exams["tests"] = o["Test_Results"]   # upstream mutates the dict the same way (:197-200)
    return exams


def _flat_keys(d, out: set) -> set:
    if isinstance(d, dict):
        for k, v in d.items():
            out.add(" ".join(norm_words(str(k).replace("_", " "))))
            _flat_keys(v, out)
    return out


ROLE_RE = re.compile(r"\b(?:the\s+)?patient(?:\s+(?:responds|says|replies|answers))?\s*:|\bthe\s+patient\s+"
                     r"(?:responds|says|replies|answers)\b|\bRESULTS\s*:", re.I)
ENV_ROLE_RE = re.compile(r"\bdoctor\s*:", re.I)
REPEAT_JACCARD = 0.8


def role_violation(doctor_text: str) -> bool:
    return bool(ROLE_RE.search(doctor_text))


def own_part(doctor_text: str) -> str:
    m = ROLE_RE.search(doctor_text)
    return doctor_text[: m.start()] if m else doctor_text


def is_repeat(text: str, earlier: list[str]) -> bool:
    w = set(norm_words(own_part(text)))
    if len(w) < 4:
        return False
    for e in earlier:
        v = set(norm_words(own_part(e)))
        if len(v) >= 4 and len(w & v) / len(w | v) >= REPEAT_JACCARD:
            return True
    return False


def test_hit(request: str, case: dict) -> bool:
    """Heuristic: does the requested test name overlap a Test_Results key (any depth)? Validate on a sample."""
    m = re.search(r"REQUEST TEST\s*:\s*\[?([^\]\n]*)", request)
    want = set(norm_words((m.group(1) if m else request).replace("_", " "))) - {"test", "tests", "and", "of", "the"}
    if not want:
        return False
    return any(want & set(k.split()) for k in _flat_keys(osce(case)["Test_Results"], set()) if k)


class Episode:
    """One AgentClinic case. Roles are callables messages -> text (see make_role)."""

    def __init__(self, case: dict, doctor: LLM, patient: LLM, measurement: LLM, moderator: LLM,
                 max_infs: int = MAX_INFS, fmt: str = "native"):
        if fmt not in ("native", "chat"):
            raise ValueError(fmt)
        self.case, self.max_infs, self.fmt = case, max_infs, fmt
        self.doctor, self.patient, self.measurement, self.moderator = doctor, patient, measurement, moderator
        o = osce(case)
        self.dx = o["Correct_Diagnosis"]
        self.presentation, self.symptoms, self.info = o["Objective_for_Doctor"], o["Patient_Actor"], exam_information(case)
        self.doc_hist = self.pat_hist = self.meas_hist = ""
        self.doc_msgs: list[dict] = []
        self.turns: list[dict] = []
        self.infs = 0
        self.verdict: str | None = None
        self.stated: str | None = None

    # --- role calls (upstream user-message templates) ---
    def _doctor(self, pi: str) -> str:
        sys = doctor_system(self.max_infs, self.infs, self.presentation)
        if self.fmt == "native":
            msgs = [{"role": "system", "content": sys},
                    {"role": "user", "content": "\nHere is a history of your dialogue: " + self.doc_hist
                     + "\n Here was the patient response: " + pi + "Now please continue your dialogue\nDoctor: "}]
        else:
            self.doc_msgs.append({"role": "user", "content": pi or "(The patient is waiting.)"})
            msgs = [{"role": "system", "content": sys}] + self.doc_msgs
        a = ws(self.doctor(msgs))
        self.doc_hist += pi + "\n\n" + a + "\n\n"
        if self.fmt == "chat":
            self.doc_msgs.append({"role": "assistant", "content": a})
        self.infs += 1
        return a

    def _patient(self, q: str) -> str:
        a = ws(self.patient([{"role": "system", "content": patient_system(self.symptoms)},
                             {"role": "user", "content": "\nHere is a history of your dialogue: " + self.pat_hist
                              + "\n Here was the doctor response: " + q + "Now please continue your dialogue\nPatient: "}]))
        self.pat_hist += q + "\n\n" + a + "\n\n"
        return a

    def _measure(self, q: str) -> str:
        a = ws(self.measurement([{"role": "system", "content": measurement_system(self.info)},
                                 {"role": "user", "content": "\nHere is a history of the dialogue: " + self.meas_hist
                                  + "\n Here was the doctor measurement request: " + q}]))
        self.meas_hist += q + "\n\n" + a + "\n\n"
        return a

    def handle(self, k: int, d: str) -> str | None:
        """Route doctor turn k (already whitespace-collapsed) exactly as upstream's loop body. Returns the next
        message for the doctor, or None once "DIAGNOSIS READY" was given (sets self.verdict / self.stated).
        Shared by run() and the SkyRL training env, so both follow the same routing."""
        flags = {"role_violation": role_violation(d), "repeat": is_repeat(d, [t["doctor"] for t in self.turns])}
        if "DIAGNOSIS READY" in d:
            self.stated = d
            self.verdict = ws(self.moderator([{"role": "system", "content": MODERATOR_SYSTEM},
                                              {"role": "user", "content": moderator_user(d, self.dx)}]))
            self.turns.append({"k": k, "doctor": d, "kind": "diagnosis", **flags})
            return None
        if "REQUEST TEST" in d:
            pi = self._measure(d)
            self.pat_hist += pi + "\n\n"
            kind = "test"
        else:
            pi = self._patient(d)
            self.meas_hist += pi + "\n\n"
            kind = "question" if d.strip() else "empty"
        self.turns.append({"k": k, "doctor": d, "kind": kind, "reply": pi, **flags,
                           "env_role_violation": kind != "test" and bool(ENV_ROLE_RE.search(pi)),
                           "hit": test_hit(d, self.case) if kind == "test" else None,
                           "normal_readings": ("NORMAL READINGS" in pi.upper()) if kind == "test" else None,
                           "dx_leak": leaks(self.dx, pi)})
        return pi

    def run(self) -> dict:
        t0, pi, outcome, err = time.time(), "", "turn_limit", None
        try:
            for k in range(self.max_infs):
                if k == self.max_infs - 1:
                    pi += FINAL_NOTE
                d = self._doctor(pi)
                pi = self.handle(k, d)
                if pi is None:
                    outcome = "diagnosed"
                    break
        except Exception as e:  # noqa: BLE001 - recorded, not retried silently
            outcome, err = "error", f"{type(e).__name__}: {e}"[:300]
        return self.record(outcome, self.verdict, self.stated, err, time.time() - t0)

    def record(self, outcome, verdict, stated, err, secs) -> dict:
        n_q = sum(t["kind"] == "question" for t in self.turns)
        tests = [t for t in self.turns if t["kind"] == "test"]
        has_tests = bool(osce(self.case)["Test_Results"])
        official = verdict is not None and verdict.lower() == "yes"
        lenient = verdict is not None and (norm_words(verdict)[:1] == ["yes"])
        commit = "none"
        if outcome == "diagnosed":
            commit = "forced" if self.turns[-1]["k"] == self.max_infs - 1 else "autonomous"
        n_rv = sum(bool(t.get("role_violation")) for t in self.turns)
        return {"case_id": self.case["_id"], "outcome": outcome, "correct": official, "correct_lenient": lenient,
                "moderator": verdict, "stated": stated, "correct_dx": self.dx, "error": err,
                "n_doctor_turns": self.infs, "n_questions": n_q, "n_tests": len(tests),
                "n_test_hits": sum(bool(t["hit"]) for t in tests),
                "n_normal_readings": sum(bool(t["normal_readings"]) for t in tests),
                "n_empty": sum(t["kind"] == "empty" for t in self.turns),
                "premature": outcome == "diagnosed" and (n_q <= 1 or (has_tests and not tests)),
                "dx_leaks_to_doctor": sum(bool(t.get("dx_leak")) for t in self.turns),
                "commitment": commit, "n_role_violations": n_rv,
                "n_env_role_violations": sum(bool(t.get("env_role_violation")) for t in self.turns),
                "n_repeats": sum(bool(t.get("repeat")) for t in self.turns),
                "protocol_completed": outcome == "diagnosed",
                "protocol_valid": outcome == "diagnosed" and n_rv == 0,
                "secs": round(secs, 1), "fmt": self.fmt, "max_infs": self.max_infs, "turns": self.turns}


def make_role(base_url: str, model: str, temperature: float = 0.05, max_tokens: int = 200,
              stop_token_ids: list[int] | None = None, no_think: bool = False, seed: int | None = 1,
              timeout: float = 300.0) -> LLM:
    """OpenAI-compatible local server (vLLM) role. Reuses the SD-Bench local client."""
    from tasks.v2_sdbench.llm import local_chat
    extra: dict = {}
    if stop_token_ids:
        extra["stop_token_ids"] = stop_token_ids
    if no_think:
        extra["chat_template_kwargs"] = {"enable_thinking": False}
    call = local_chat(base_url, model, temperature=temperature, max_tokens=max_tokens, seed=seed,
                      extra_body=extra or None, timeout=timeout)

    def f(messages: list[dict]) -> str:
        return call(messages).choices[0].message.content or ""
    f.model_id = call.model_id  # type: ignore[attr-defined]
    return f


def summarize(rows: list[dict]) -> dict:
    """Aggregates with explicit denominators. Accuracy is official (strict moderator) unless named lenient."""
    n = len(rows)
    if not n:
        return {"n": 0}
    r3 = lambda x: round(x, 3)  # noqa: E731
    m = lambda k, rs=rows: r3(sum(float(r[k]) for r in rs) / len(rs)) if rs else None  # noqa: E731
    rate = lambda f, rs=rows: r3(sum(bool(f(r)) for r in rs) / len(rs)) if rs else None  # noqa: E731
    done = [r for r in rows if r["protocol_completed"]]
    valid = [r for r in rows if r["protocol_valid"]]
    turns = sum(r["n_doctor_turns"] for r in rows)
    return {"n": n,
            "accuracy": m("correct"), "accuracy_lenient": m("correct_lenient"),
            "n_protocol_completed": len(done), "accuracy_given_completed": m("correct", done),
            "n_protocol_valid": len(valid), "accuracy_given_valid": m("correct", valid),
            "protocol_completed_rate": r3(len(done) / n), "protocol_valid_rate": r3(len(valid) / n),
            "autonomous_commit_rate": rate(lambda r: r["commitment"] == "autonomous"),
            "forced_commit_rate": rate(lambda r: r["commitment"] == "forced"),
            "no_commit_rate": rate(lambda r: r["commitment"] == "none"),
            "error_rate": rate(lambda r: r["outcome"] == "error"),
            "mean_doctor_turns": m("n_doctor_turns"), "mean_questions": m("n_questions"),
            "mean_tests": m("n_tests"), "test_use_rate": rate(lambda r: r["n_tests"] > 0),
            "mean_test_hits": m("n_test_hits"), "mean_normal_readings": m("n_normal_readings"),
            "role_violation_episode_rate": rate(lambda r: r["n_role_violations"] > 0),
            "role_violation_turn_rate": r3(sum(r["n_role_violations"] for r in rows) / max(1, turns)),
            "env_role_violation_episode_rate": rate(lambda r: r["n_env_role_violations"] > 0),
            "repeat_episode_rate": rate(lambda r: r["n_repeats"] > 0),
            "repeat_turn_rate": r3(sum(r["n_repeats"] for r in rows) / max(1, turns)),
            "premature_rate": m("premature"),
            "empty_turn_rate": r3(sum(r["n_empty"] for r in rows) / max(1, turns)),
            "episodes_with_dx_leak": sum(r["dx_leaks_to_doctor"] > 0 for r in rows),
            "mean_secs": m("secs")}


def prompt_fingerprint() -> str:
    """SHA-256 of every prompt template, rendered with placeholders: changes iff a prompt changes."""
    import hashlib
    parts = [doctor_system(MAX_INFS, 0, "{PRESENTATION}"), patient_system("{SYMPTOMS}"),
             measurement_system("{INFO}"), MODERATOR_SYSTEM, moderator_user("{DX}", "{CORRECT}"), FINAL_NOTE,
             "\nHere is a history of your dialogue: ", "Now please continue your dialogue\nDoctor: ",
             "Now please continue your dialogue\nPatient: ", "\n Here was the doctor measurement request: "]
    return hashlib.sha256("\x00".join(parts).encode()).hexdigest()


def dumps(row: dict) -> str:
    return json.dumps(row, ensure_ascii=False)
