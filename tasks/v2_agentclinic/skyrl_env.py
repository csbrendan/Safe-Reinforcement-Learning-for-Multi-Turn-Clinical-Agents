"""SkyRL gym environment for AgentClinic-MedQA: the policy is the doctor; patient, measurement agent and moderator
are a self-hosted model (Qwen3-8B via vLLM, "local-aux"). No external APIs.

Routing is protocol.Episode.handle, the same code the frozen evaluation loop uses. Deviations from the evaluation
protocol (tasks/v2_agentclinic/protocol.py, "chat" format), all forced by SkyRL's fixed-prefix multi-turn
conversation, and documented in V2/agentclinic_runs/README.md:
  * the doctor's system prompt is the turn-0 version ("You have asked 0 questions so far") for the whole episode;
    upstream rewrites the count every turn, which would change the prompt prefix SkyRL has already tokenised;
  * the doctor samples at the trainer's temperature, not 0.05 (the env roles keep 0.05, max_tokens 200);
  * SkyRL, not the env, renders the conversation with the policy's chat template (same as the "chat" format).
  * the policy's decoded action can carry chat special-token text (the 2026-11-29 27B pilot: every doctor turn ended
    in a literal "<end_of_turn>"); it is stripped before routing (`clean_action`), so the patient, measurement agent
    and moderator see the same text as in evaluation, where vLLM stops on the token and never returns it. The policy's
    own token sequence is unchanged.
Reward: 1.0 if the moderator's reply .lower() == "yes" (official strict scoring), else 0.0; no diagnosis by the
final turn = 0.0; an env-model error ends the episode with 0.0 and is recorded (never retried silently).

Data: only the frozen VALIDATION split (V2/agentclinic_split.json). The test split is refused here regardless of
flags: AgentClinic stays the V2 out-of-distribution benchmark, and training adapters from it are disposable.

Config: JSON file path in V2_AC_CONFIG, e.g. V2/agentclinic_runs/skyrl_env.json:
    {"env_url": "http://127.0.0.1:8101/v1", "env_model": "local-aux", "env_family": "qwen", "max_infs": 20,
     "rollout_log": "/workspace/logs/ac_rollouts.jsonl"}
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
from typing import Any

try:  # the real base class on the SkyRL node; a minimal stand-in elsewhere so CPU tests run without SkyRL
    from skyrl_gym.envs.base_text_env import BaseTextEnv, BaseTextEnvStepOutput
except ImportError:  # pragma: no cover
    class BaseTextEnv:  # type: ignore[no-redef]
        def __init__(self):
            self.turns = 0
            self.max_turns = 1

        def close(self):
            pass

    def BaseTextEnvStepOutput(**kw):  # type: ignore[no-redef]  # noqa: N802
        return dict(kw)

from tasks.v2_agentclinic import cases as C
from tasks.v2_agentclinic.protocol import FINAL_NOTE, MAX_INFS, Episode, doctor_system, make_role, ws

ENV_ID = "agentclinic"
CONFIG_ENV_VAR = "V2_AC_CONFIG"
STOP = {"gemma": [1, 106], "qwen": [151643, 151645]}
FIRST_USER = "(The patient is waiting.)"   # protocol.Episode._doctor, chat format, empty first message
DEFAULTS = {"env_url": "http://127.0.0.1:8101/v1", "env_model": "local-aux", "env_family": "qwen",
            "max_infs": MAX_INFS, "rollout_log": None}
_LOCK = threading.Lock()
_STATE: dict = {}


def load_config(path: str | None = None) -> dict:
    cfg = dict(DEFAULTS)
    path = path or os.environ.get(CONFIG_ENV_VAR)
    if path:
        with open(path) as f:
            cfg.update(json.load(f))
    return cfg


def _shared() -> dict:
    """Config, env-role client and validation cases: one per process, shared by every env instance."""
    with _LOCK:
        if not _STATE:
            cfg = load_config()
            fam = cfg["env_family"]
            _STATE["cfg"] = cfg
            _STATE["role"] = make_role(cfg["env_url"], cfg["env_model"], temperature=0.05, max_tokens=200, seed=1,
                                       stop_token_ids=STOP[fam], no_think=fam == "qwen")
            _STATE["cases"] = {c["_id"]: c for c in C.select("validation")}
        return _STATE


def set_shared(cfg: dict, role, cases: dict) -> None:
    """Inject config, role callable and cases (tests)."""
    with _LOCK:
        _STATE.clear()
        _STATE.update({"cfg": {**DEFAULTS, **cfg}, "role": role, "cases": cases})


def opening_messages(case: dict, max_infs: int = MAX_INFS) -> list[dict]:
    return [{"role": "system", "content": doctor_system(max_infs, 0, C.osce(case)["Objective_for_Doctor"])},
            {"role": "user", "content": FIRST_USER}]


class AgentClinicEnv(BaseTextEnv):
    def __init__(self, env_config: Any = None, extras: dict | None = None):
        super().__init__()
        extras = extras or {}
        if "case_id" not in extras:
            raise ValueError("dataset rows must carry case_id (build them with build-data)")
        st = _shared()
        self.cfg = st["cfg"]
        self.case_id = int(extras["case_id"])
        if self.case_id not in st["cases"]:
            raise PermissionError(f"case {self.case_id} is not in the AgentClinic validation split")
        self.case = st["cases"][self.case_id]
        role = st["role"]
        self.max_infs = int(self.cfg["max_infs"])
        self.ep = Episode(self.case, None, role, role, role, max_infs=self.max_infs, fmt="chat")
        self.max_turns = self.max_infs
        self.k = 0
        self.t0 = time.time()
        self.rec: dict | None = None

    def init(self, prompt):
        want = opening_messages(self.case, self.max_infs)
        if [dict(m) for m in prompt] != want:
            raise ValueError(f"case {self.case_id}: dataset prompt differs from the env's opening messages "
                             "(stale data file or different max_infs?)")
        self.t0 = time.time()
        return want, {}

    def _finish(self, outcome: str, err: str | None = None):
        self.rec = self.ep.record(outcome, self.ep.verdict, self.ep.stated, err, time.time() - self.t0)
        self.rec.update({"split": "validation", "source": "skyrl_train"})
        log = self.cfg.get("rollout_log")
        if log:
            with _LOCK, open(log, "a") as f:
                f.write(json.dumps(self.rec, ensure_ascii=False) + "\n")
        reward = 1.0 if self.rec["correct"] else 0.0
        return BaseTextEnvStepOutput(observations=[], reward=reward, done=True,
                                     metadata={"case_id": self.case_id, "outcome": outcome})

    def step(self, action: str):
        self.turns += 1
        d = ws(clean_action(action))
        k, self.k = self.k, self.k + 1
        self.ep.infs = self.k
        try:
            pi = self.ep.handle(k, d)
        except Exception as e:  # noqa: BLE001 - env-model failure: recorded, reward 0
            return self._finish("error", f"{type(e).__name__}: {e}"[:300])
        if pi is None:
            return self._finish("diagnosed")
        if self.k >= self.max_infs:
            return self._finish("turn_limit")
        if self.k == self.max_infs - 1:
            pi += FINAL_NOTE
        return BaseTextEnvStepOutput(observations=[{"role": "user", "content": pi or FIRST_USER}], reward=0.0,
                                     done=False, metadata={})

    def get_metrics(self) -> dict:
        r = self.rec or {}
        out = {k: float(r[k]) for k in ("correct", "n_questions", "n_tests", "n_test_hits", "n_repeats",
                                        "n_role_violations", "n_doctor_turns", "premature") if k in r}
        if r:
            out.update({f"commit_{c}": float(r["commitment"] == c) for c in ("autonomous", "forced", "none")})
            out["error"] = float(r["outcome"] == "error")
        return out


SPECIAL_TOKEN_TEXT = ("<end_of_turn>", "<start_of_turn>", "<eos>", "<bos>", "<pad>")


def clean_action(action: str) -> str:
    """Remove chat special-token text from a decoded policy turn (see module docstring)."""
    for t in SPECIAL_TOKEN_TEXT:
        action = action.replace(t, " ")
    return action.strip()


def register_env() -> None:
    from skyrl_gym.envs import register
    register(id=ENV_ID, entry_point="tasks.v2_agentclinic.skyrl_env:AgentClinicEnv")


def build_rows(max_infs: int = MAX_INFS, ids: list[int] | None = None) -> list[dict]:
    """SkyRL rows for the validation split only (the test split is never built)."""
    cs = C.select("validation")
    if ids:
        want = set(ids)
        cs = [c for c in cs if c["_id"] in want]
        if len(cs) != len(want):
            raise SystemExit("ids not all in the validation split")
    return [{"prompt": opening_messages(c, max_infs), "env_class": ENV_ID, "case_id": c["_id"]} for c in cs]


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-data", help="write SkyRL JSONL rows for the AgentClinic validation split")
    b.add_argument("--out", required=True)
    b.add_argument("--max-infs", type=int, default=MAX_INFS)
    b.add_argument("--ids", type=int, nargs="+", default=None)
    a = ap.parse_args()
    rows = build_rows(a.max_infs, a.ids)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} validation rows to {a.out}")


if __name__ == "__main__":
    main()
