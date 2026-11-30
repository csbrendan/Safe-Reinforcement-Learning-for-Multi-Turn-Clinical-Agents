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

### chat (primary), base MedGemma 4B, 50 validation cases, k = 1 (finished 2026-11-29 10:40 PST)

| Metric | Value | n |
|---|---|---|
| Accuracy (unconditional) | **0.26** | 13 / 50 |
| Accuracy given completed / given valid | 0.271 / 0.271 | 13 / 48 |
| Commitment: autonomous / forced / none | 0.34 / **0.62** / 0.04 | 17 / 31 / 2 |
| Test use (≥ 1 test) | 0.38 (mean 1.08 tests per case) | 19 / 50 |
| Repeated questions | 0.54 of episodes, 0.23 of turns | 27 / 50 |
| Role violations (doctor / env) | 0 / 0 | |
| Premature commitment | 0.56 (mostly committing with no tests on cases that have tests) | 28 / 50 |
| Mean doctor turns / questions | 17.4 / 15.4 | |

Strict and lenient moderator scoring agree. One episode had the patient reveal the diagnosis. The doctor follows
the interface but gathers by rote: most episodes run to the forced final turn and rarely use tests.

### native (reference), base MedGemma 4B, 50 validation cases, k = 1 (finished 2026-11-29 13:48 PST)

| Metric | Value | n |
|---|---|---|
| Accuracy (unconditional) | **0.08** (lenient 0.10) | 4 / 50 |
| Accuracy given completed | 0.286 | 4 / 14 |
| Accuracy given valid (completed, no role violation) | 0.25 | 1 / 4 |
| Commitment: autonomous / forced / none | 0.20 / 0.08 / **0.72** | |
| Doctor role violations | 0.58 of episodes, 0.32 of turns | 29 / 50 |
| Env role violations (patient writes `Doctor:` lines) | 0.54 of episodes | |
| Repeated questions | 0.92 of episodes, 0.57 of turns | |
| Test use (≥ 1 test) | 0.34 (mean 1.32 tests per case) | |

**Native vs chat:** accuracy is about the same once an episode completes (0.29 vs 0.27). Native's low unconditional
score comes mostly from interface failures: the doctor writes the patient's lines, loops, and never emits the
diagnosis tag. That's why chat is the primary comparison for arms A/B/C, and native is reported only as the
upstream reference.

### 27B prompting-only (chat), RunPod H100, 50 validation cases (finished 2026-11-29 14:06 PST)

Accuracy **0.64** (32 / 50). Autonomous commit 0.82. Tests used in 100% of cases (mean 4.56). Mean 11.1 questions. No
repeats, no role violations, no premature commits. The matched 4B vs 27B table, the paired test and the caveats are
in [`baseline_comparison.md`](baseline_comparison.md). Per-run frozen configs, summaries and trajectories are in
[`artifacts/2026-11-29/baselines/`](artifacts/2026-11-29/baselines/).

## Training-env deviations (SkyRL, `tasks/v2_agentclinic/skyrl_env.py`)

Training on **validation cases only**, with disposable adapters. These deviations are forced by SkyRL's fixed-prefix
multi-turn conversation. They apply to training rollouts only; evaluations keep the frozen protocol above.

- **System prompt:** the doctor's system prompt stays at its turn-0 version ("You have asked 0 questions so far").
  Upstream rewrites the count every turn.
- **Sampling:** the doctor samples at the trainer's temperature (1.0), not 0.05. Env roles keep 0.05, 200 tokens.
- **Chat template:** the conversation is rendered with a training-only Gemma chat template that drops the
  role-alternation guard (`V2/skyrl/patch_gemma_template.py`). It is verified byte-identical on alternating
  conversations.
- **Special-token text (fixed 2026-11-29):** in the 27B pilot, every decoded doctor turn ended in a literal
  `<end_of_turn>`, which the env roles saw; evaluation never shows it. `skyrl_env.clean_action` now strips it
  before routing. Pilot rewards were computed before the fix; those adapters were disposable feasibility runs.
- **Same as the eval protocol:** routing (`Episode.handle` is shared with the eval loop, with a parity test), the
  final-turn note, the 20-turn limit and the strict moderator reward (1 if the reply `.lower() == "yes"`, else 0).
