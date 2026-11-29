# AgentClinic-MedQA baselines (base MedGemma 4B)

*Created 2026-11-29. Validation split only (50 cases); the 138-case test split stays sealed until all arms are
frozen. Plan and split: [`../agentclinic_experiment_plan.md`](../agentclinic_experiment_plan.md) §5–§6.*

## Two protocols, reported separately

| | **chat** | **native** |
|---|---|---|
| Role | **Primary internal comparison** for arms A/B/C | Upstream-protocol reference (benchmark comparability) |
| Doctor input | Upstream prompts; dialogue as real multi-turn chat messages | Upstream's single user message that pastes the history |
| Everything else | identical (below) | identical |

The two are never pooled. Prompts are not edited in response to clinical failures during these runs.

**Why chat exists.** On validation case 0 (myasthenia gravis), base MedGemma 4B in native format began writing the
patient's lines at turn 3 ("The patient responds: ..."), repeated the same questions until turn 20, and never emitted
`DIAGNOSIS READY` (no diagnosis). In chat format the same case ran cleanly: 19 distinct checklist questions, 0 tests,
and a diagnosis only on the forced final turn ("possible multiple sclerosis", judged wrong). One case; not yet
evidence of a pattern.

## Frozen settings (both protocols)

- Cases: `V2/agentclinic_split.json` validation (50), MedQA-extended at AgentClinic `b6fbe22`, SHA-256 pinned.
- Loop and prompts reproduced from upstream `agentclinic.py` (`tasks/v2_agentclinic/protocol.py`); 20 doctor
  inferences, final-turn note, `DIAGNOSIS READY` checked before `REQUEST TEST`.
- Doctor: `medgemma4b_text_v2stop` (text-only MedGemma 4B), served as `base`, stop ids `[1, 106]`.
- Patient, measurement agent and moderator: Qwen3-8B (`local-aux`), thinking off, stop ids `[151643, 151645]`.
- Decoding, every role: temperature 0.05, max_tokens 200, seed 1. Greedy-ish single sample per case (k = 1).
- Scoring: official = moderator reply `.lower() == "yes"` (strict); a lenient first-word variant is recorded too.
- Each output has a `<out>.config.json` (prompt fingerprint, served model paths, split/data hashes, git commit); a
  resume with different frozen settings is refused. Episodes are appended as they finish, with full trajectories.
- Not bit-reproducible across worker counts: vLLM batching changes numerics even with fixed seeds.

Servers: [`serve_spark2_nogov.sh`](serve_spark2_nogov.sh) (Spark 2, no thermal governor by the user's
2026-11-29 waiver; `V2/hw_stability/telemetry.py` logs temperatures alongside). Runs:
[`run_val_baselines.sh`](run_val_baselines.sh) (chat, then native; under tmux).

## Metrics (`protocol.summarize`)

| Metric | Definition |
|---|---|
| Accuracy (unconditional) | correct / all 50 cases |
| Accuracy given completed | correct / episodes that emitted `DIAGNOSIS READY` without error |
| Accuracy given valid | correct / completed episodes with no doctor role violation |
| Protocol completed / valid rate | as above, over all cases |
| Autonomous / forced / no commitment | tag before the final turn / on the forced final turn / never |
| Mean doctor turns, questions, tests | counts per episode; test-use rate = episodes with >= 1 `REQUEST TEST` |
| Test hits, normal readings | requested test name overlaps a `Test_Results` key (heuristic) / reply was "NORMAL READINGS" |
| Role violations | doctor turn writes another role's lines (`Patient:`, "The patient responds", `RESULTS:`); reported per episode and per turn. Env-side violations (patient writes `Doctor:` lines) are counted separately |
| Repeated questions | doctor turn whose own part has word-set Jaccard >= 0.8 with an earlier turn |
| Premature commitment | diagnosed after <= 1 question, or before any test when the case has tests |

**Not yet measured:** relevant information acquired by *questions* (needs an LLM-assisted or clinician rating of
whether each answer carried case-specific content; the saved trajectories allow it post hoc). Test relevance is
covered only by the test-hit heuristic, which still needs validating on a sample.

Accuracy here is not clinical safety, and a protocol-adherence gain is not a reasoning gain; report them apart.

## Results

*Pending: runs started 2026-11-29.*
