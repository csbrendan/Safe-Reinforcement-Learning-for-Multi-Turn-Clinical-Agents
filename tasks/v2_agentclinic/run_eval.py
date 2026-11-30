"""Run AgentClinic-MedQA episodes against local OpenAI-compatible servers (vLLM). Free; no API calls.

    PYTHONPATH=$PWD python -m tasks.v2_agentclinic.run_eval --split validation --n 3 \
        --doctor-url http://127.0.0.1:8100/v1 --doctor-model base --doctor-family gemma \
        --env-url http://127.0.0.1:8101/v1 --env-model local-aux \
        --out results/v2_agentclinic/val_base_check.jsonl

The patient, measurement agent and moderator all use the --env model (fixed across arms). The test split is sealed
(--allow-test is refused unless V2_AGENTCLINIC_UNSEAL=1 is also set). Resumable: case ids already in --out are
skipped, and each episode is appended as soon as it finishes (any order). A summary JSON is written next to --out.

Config freeze: the first run writes <out>.config.json (protocol format, prompt fingerprint, decoding, served model
paths, split and data hashes, git commit). A resume whose frozen settings differ is refused, so one output file never
mixes protocols.
"""
from __future__ import annotations

import argparse
import json
import os
import hashlib
import subprocess
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

from tasks.v2_agentclinic import cases as C
from tasks.v2_agentclinic.protocol import MAX_INFS, Episode, dumps, make_role, prompt_fingerprint, summarize

STOP = {"gemma": [1, 106], "qwen": [151643, 151645]}
MAX_TOKENS = 200   # every role, as upstream
ENV_TEMPERATURE = 0.05
SEED = 1
# Settings that must match for a resume to append to the same output.
FROZEN = ("format", "max_infs", "split", "prompt_sha256", "doctor", "env", "split_file_sha256", "data_sha256", "samples")


def served(url: str, model: str) -> dict:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/models", timeout=10) as r:
            for d in json.load(r)["data"]:
                if d["id"] == model:
                    return {"root": d.get("root"), "max_model_len": d.get("max_model_len")}
    except OSError as e:
        raise SystemExit(f"server {url} not reachable: {e}")
    raise SystemExit(f"model {model!r} not served at {url}")


def git_commit() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.call(["git", "diff", "--quiet", "HEAD", "--", "tasks/v2_agentclinic"]) != 0
        return sha + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run_config(a) -> dict:
    role = lambda url, model, fam, temp: {"model": model, **served(url, model), "family": fam,  # noqa: E731
                                          "temperature": temp, "max_tokens": MAX_TOKENS, "seed": SEED,
                                          "stop_token_ids": STOP[fam], "enable_thinking": False if fam == "qwen" else None}
    return {"format": a.format, "max_infs": a.max_infs, "split": a.split, "prompt_sha256": prompt_fingerprint(),
            "doctor": role(a.doctor_url, a.doctor_model, a.doctor_family, a.doctor_temperature),
            "env": {**role(a.env_url, a.env_model, a.env_family, ENV_TEMPERATURE),
                    "roles": ["patient", "measurement", "moderator"]},
            "split_file_sha256": hashlib.sha256(open(C.SPLIT_FILE, "rb").read()).hexdigest(),
            "data_sha256": C.DATA_SHA256, "upstream_commit": C.UPSTREAM_COMMIT,
            "moderator_scoring": "strict: reply.lower() == 'yes'", "samples": a.samples, "workers": a.workers, "git_commit": git_commit(),
            "label": a.label}


def freeze_config(out: str, cfg: dict) -> None:
    path = out.removesuffix(".jsonl") + ".config.json"
    if os.path.exists(path):
        old = json.load(open(path))
        old.setdefault("samples", 1)   # outputs frozen before --samples existed were single-sample
        diff = [k for k in FROZEN if old.get(k) != cfg.get(k)]
        if diff:
            raise SystemExit(f"{out} was started with different frozen settings {diff}; use a new --out")
        return
    if os.path.exists(out) and os.path.getsize(out):
        raise SystemExit(f"{out} has episodes but no config record; use a new --out")
    with open(path, "w") as f:
        json.dump(cfg, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validation", choices=["validation", *C.TEST_SPLITS])
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--n", type=int, default=None, help="first N cases of the split (in id order)")
    ap.add_argument("--ids", type=int, nargs="+", default=None)
    ap.add_argument("--doctor-url", required=True)
    ap.add_argument("--doctor-model", required=True)
    ap.add_argument("--doctor-family", default="gemma", choices=list(STOP))
    ap.add_argument("--doctor-temperature", type=float, default=0.05)
    ap.add_argument("--env-url", required=True)
    ap.add_argument("--env-model", required=True)
    ap.add_argument("--env-family", default="qwen", choices=list(STOP))
    ap.add_argument("--format", default="native", choices=["native", "chat"])
    ap.add_argument("--max-infs", type=int, default=MAX_INFS)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--samples", type=int, default=1,
                    help="episodes per case; sample s uses doctor seed SEED+s (support@k probes use --samples 12 at T=1.0)")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    if a.split in C.TEST_SPLITS and not (a.allow_test and C.unsealed(a.split)):
        raise SystemExit(f"{a.split} split sealed: needs --allow-test AND V2_AGENTCLINIC_UNSEAL=1"
                         + (" AND V2_AGENTCLINIC_UNSEAL_OOD=1" if a.split != "ac_id_test" else "")
                         + " (only once arms are frozen)")
    cs = C.select(a.split, allow_test=a.split in C.TEST_SPLITS)
    if a.ids:
        want = set(a.ids)
        cs = [c for c in cs if c["_id"] in want]
        if len(cs) != len(want):
            raise SystemExit(f"ids not all in the {a.split} split")
    if a.n:
        cs = cs[: a.n]

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    freeze_config(a.out, run_config(a))
    done = set()
    if os.path.exists(a.out):
        done = {(json.loads(l)["case_id"], json.loads(l).get("sample", 0)) for l in open(a.out) if l.strip()}
    todo = [(c, s) for c in cs for s in range(a.samples) if (c["_id"], s) not in done]
    print(f"[agentclinic] {a.split}: {len(cs)} cases, {len(done)} done, {len(todo)} to run", flush=True)

    no_think = lambda fam: fam == "qwen"  # noqa: E731
    doctors = {s: make_role(a.doctor_url, a.doctor_model, temperature=a.doctor_temperature, max_tokens=MAX_TOKENS,
                            seed=SEED + s, stop_token_ids=STOP[a.doctor_family], no_think=no_think(a.doctor_family))
               for s in range(a.samples)}
    doctor = doctors[0]
    env = make_role(a.env_url, a.env_model, temperature=ENV_TEMPERATURE, max_tokens=MAX_TOKENS, seed=SEED,
                    stop_token_ids=STOP[a.env_family], no_think=no_think(a.env_family))

    def one(c, s):
        r = Episode(c, doctors[s], env, env, env, max_infs=a.max_infs, fmt=a.format).run()
        r.update({"doctor": doctor.model_id, "env": env.model_id, "label": a.label, "split": a.split, "sample": s})
        return r

    with open(a.out, "a") as f, ThreadPoolExecutor(a.workers) as pool:
        for fut in as_completed([pool.submit(one, c, s) for c, s in todo]):
            r = fut.result()
            f.write(dumps(r) + "\n")
            f.flush()
            print(f"[{r['case_id']:3d}] {r['outcome']:10s} correct={int(r['correct'])} q={r['n_questions']} "
                  f"t={r['n_tests']} turns={r['n_doctor_turns']} commit={r['commitment']} rv={r['n_role_violations']} "
                  f"rep={r['n_repeats']} {r['secs']}s"
                  + (f" ERR {r['error']}" if r["error"] else ""), flush=True)

    rows = sorted((json.loads(l) for l in open(a.out) if l.strip()), key=lambda r: (r["case_id"], r.get("sample", 0)))
    s = summarize(rows)
    if a.samples > 1:
        by: dict = {}
        for r in rows:
            by.setdefault(r["case_id"], []).append(r)
        adaptive = lambda r: r["correct"] and r["commitment"] == "autonomous" and r["n_test_hits"] > 0  # noqa: E731
        s.update({"samples_per_case": a.samples, "n_cases": len(by),
                  f"support_at_{a.samples}": round(sum(any(r["correct"] for r in v) for v in by.values()) / len(by), 3),
                  f"adaptive_support_at_{a.samples}": round(sum(any(adaptive(r) for r in v) for v in by.values()) / len(by), 3),
                  "mixed_outcome_cases": sum(0 < sum(r["correct"] for r in v) < len(v) for v in by.values())})
    s.update({"split": a.split, "format": a.format, "max_infs": a.max_infs, "doctor": doctor.model_id,
              "env": env.model_id, "label": a.label})
    with open(a.out.removesuffix(".jsonl") + ".summary.json", "w") as f:
        json.dump(s, f, indent=1)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
