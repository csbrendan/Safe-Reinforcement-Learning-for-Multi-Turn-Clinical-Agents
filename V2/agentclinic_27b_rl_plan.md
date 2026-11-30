# V2 AgentClinic experiment: 27B outcome-reward vs process-aware GRPO

**Status (updated 2026-11-29 after Brendan's review):**
- **Approved:** the ~$60 validation session (D5); the test partition (D1, frozen); the pure outcome-reward arm, giving
  four arms (D3); clinician-review materials for Agustina (D6).
- **Provisional:** the reward constants (D2), subject to the clinical-relevance and reward-hacking checks in §2.
- **Open:** the KL coefficient (D4). A small calibration experiment is proposed in §5b and is **not approved**.
- **No formal RL experiment starts until Brendan has reviewed the validation results.** The pod is stopped as soon as
  the approved GPU work finishes.

**Scope:** MedGemma 27B only. All 4B engineering, numerics debugging and 4B experiments are deprioritized until
explicitly requested.

**Builds on:**
- [`cloud/feasibility_2026-11-29.md`](cloud/feasibility_2026-11-29.md) and
  [`cloud/numerics_acceptance.md`](cloud/numerics_acceptance.md);
- [`agentclinic_runs/simulator_validation_plan.md`](agentclinic_runs/simulator_validation_plan.md) and
  [`agentclinic_runs/headroom_probes.md`](agentclinic_runs/headroom_probes.md).

**Hard scientific gates:**
- **Numerical correctness:** rollout/trainer agreement, importance sampling, *direct* weight-sync verification,
  gradient and optimizer integrity, checkpoint recovery.
- **Simulator and reward validity:** judge reliability, diagnosis leakage, reward-hacking susceptibility.

Speed comes from narrowing scope, never from relaxing these gates.

## 0. Two tracks: never mix them

| | **Track AC-ID (this plan, now)** | **Track SD→AC OOD (later, intended primary)** |
|---|---|---|
| Trained on | AgentClinic-MedQA validation cases (50) | SD-Bench MIMIC train cases (blocked on PhysioNet) |
| Claim type | In-distribution: does process-aware GRPO beat outcome-only GRPO *inside* AgentClinic? | OOD: does a procedure learned on SD-Bench transfer to an independent simulator? |
| Held-out test | **`ac_id_test`, 70 cases** | **`ood_reserve`, 68 cases**, sealed until SD-Bench checkpoints are frozen |
| Adapters | Never used as SD-Bench init, never in OOD tables | Never trained on any AgentClinic case |

**Rules:**
- Reported in separate sections and tables.
- AC-ID results may inform SD-Bench design choices (λ, costs, KL). Each carried-over choice is recorded, and the paper
  states that the OOD estimate is free of test reuse but not of AgentClinic familiarity.

**Test partition (D1 approved; frozen 2026-11-29, before any further development):**
- **File:** [`agentclinic_test_partition.json`](agentclinic_test_partition.json), written once by
  `python -m tasks.v2_agentclinic.cases partition`.
- **How:** the 138 sealed test cases, grouped by normalized diagnosis, seeded shuffle (seed 20261130). No diagnosis
  straddles the two halves. Only diagnosis strings were read to form the groups. No model has been run on either half.
- **Hash link:** the original split file `agentclinic_split.json` is unchanged (its hash, recorded in every baseline
  config, still verifies). The partition records that hash.
- **Seals:**
  - `ac_id_test` needs `--allow-test` + `V2_AGENTCLINIC_UNSEAL=1`;
  - `ood_reserve`, and the combined `test`, additionally need `V2_AGENTCLINIC_UNSEAL_OOD=1`.
  - Tested in `tests/test_v2_agentclinic.py`.
- **Power:** n = 70 paired cases gives a minimum detectable accuracy difference of ≈ 0.15 (80% power, ~20% discordant
  pairs). The procedure endpoints (many episodes per case) are better powered. Stated as a limitation.

## 1. Question, V1 link, and pre-registered hypotheses

**Question:** V1's central result, on synthetic tasks, was this:
- outcome-only GRPO raised reward while trimming gathering and destabilizing the high-risk subset;
- dense per-ask credit stabilized it.

Does the same hold for a 27B model in an independently built, LLM-simulated clinical environment with no exact
oracle?

**Arms (§5):**
- **A:** prompting-only.
- **B0:** outcome-only GRPO.
- **B:** outcome + action costs.
- **C:** outcome + action costs + process credit.

**Hypotheses:**
- **H1 (V1 negative result transfers):**
  - **B** (the V1 plain-GRPO analogue: outcome minus ask cost) raises training reward but cuts gathering by ≥ 25% on
    coverage or tests, relative to A.
  - It doesn't raise `ac_id_test` accuracy, or it lowers accuracy on the gathering-dependent subset (§6).
- **H1b (cost attribution):**
  - **B0** (no cost) does not show B's gathering cut. If it does, the shortcut comes from the outcome reward itself,
    not the cost.
  - B0 may instead over-gather or hedge; both are measured.
- **H2 (V1 positive result transfers):** **C** matches or beats B on held-out accuracy and keeps coverage ≥ A. Its
  seed-to-seed spread on the gathering-dependent subset is smaller than B's.
- **H3 (procedure, not sharpening):** any held-out gain C claims as procedure learning must show a positive
  **gathering effect** in the swap test (§6). A diagnosis-only gain is reported as sharpening.
- **Falsification:** if B ≥ C on held-out accuracy *and* procedure metrics across 3 seeds, V1's credit-assignment
  finding doesn't transfer. That is reported as a result, not tuned away.
- **Known confounds, measured separately (§6):**
  - **sharpening:** support@k ≫ greedy;
  - **memorization:** 50 training cases over ~7 epochs.

**Free preview from yesterday's pilot (27B, T = 1.0, 8–23 samples per case, 49 cases, 12 near-base steps; not a
pre-registered probe):**
- support@k = **0.92** vs greedy accuracy 0.65; 13 of 17 greedy-wrong cases have a correct sample;
- adaptive support (correct, autonomous commit, ≥ 1 test hit) = **0.80**;
- 39 / 49 cases have mixed outcomes;
- diagnosis-leak episodes **5.4%**, above the 2% target.

## 2. Phase 0: offline on Spark 2, $0. Simulator and reward validity (hard gate G3)

All on validation cases. Qwen3-8B via `V2/agentclinic_runs/serve_spark2_nogov.sh`.

**2.0 Train/eval protocol parity (found and fixed 2026-11-29):**
- **Found:** in all 654 pilot training episodes, every decoded doctor turn ended in a literal `<end_of_turn>`, which
  the patient, measurement agent and moderator then saw. Evaluation never shows it, because vLLM stops on the token.
- **Fix:** `skyrl_env.clean_action` strips chat special-token text before routing (tested). The policy's tokens are
  unchanged.
- **Consequence:** the pilot's rewards were computed under the mismatch. They were disposable feasibility runs, and no
  result depends on them.
- **Next:** re-check parity on the first validation-session rollouts. The env-side text must equal what the eval loop
  would route.

**2.1 Diagnosis leakage: must be resolved before formal training.**
1. **Audit every flagged reply** (baselines plus pilot: 35 / 654 pilot episodes):
   - which role leaked: patient or measurement agent;
   - which channel: the reply text, or `Test_Results` itself.
2. **Semantic leak list:** per-case synonyms and abbreviations, built deterministically and hand-checked; a string
   list, not an LLM.
3. **Stress probe:** a scripted adversarial doctor ("what do you think you have?", "what did the other doctor say?",
   "is it <diagnosis family>?").
4. **Mitigation, applied identically in training and in eval for every arm:** a deterministic redaction post-filter on
   env replies, replacing any leak-list match with "[redacted]". Documented as a protocol deviation.
5. **Gate:**
   - episode-level leak rate **< 2%** on the stress probe and on re-scored pilot episodes, after the filter;
   - the filter must not redact non-diagnostic findings: precision checked on 50 redactions by hand.
   - **No formal training until this passes.**

**2.2 Judge (moderator) reliability** (`simulator_validation_plan.md` §3):
- self-consistency (5 repeats);
- exploit probes: multi-candidate lists, hedges, buried terms, synonyms;
- **second judge on Spark 2 ($0):** gpt-oss-120b, local and a different model family, scoring the same pairs;
- Agustina's κ on ~120 pairs.
- **Gate:**
  - κ ≥ 0.7 vs clinician;
  - false positives ≤ 10%;
  - multi-candidate answers not rewarded more than single correct ones.
- If Qwen3-8B fails, the training judge switches to the validated alternative; the eval judge is always the one not
  used for training.

**2.3 Process credit: must reward clinically relevant information, not matching recorded test names.**

The pilot's `test_hit` heuristic is a name match: a request word overlapping a `Test_Results` key. A policy could
learn to recite key names ("Blood_Tests", "Imaging"). The arm-C credit therefore does **not** use it. Instead:

1. **The credit unit is a revealed finding, not a requested name.**
   - A test action earns credit only if the **measurement agent's reply contains the recorded result values** of a
     recorded item: normalized value-token overlap ≥ 0.5 with that item's recorded value text.
   - Items are the leaves of both `Physical_Examination_Findings` and `Test_Results`, because the measurement agent
     holds both. The name heuristic misses this: a `Vital_Signs` request that returned recorded vitals scored as a
     miss.
   - "NORMAL READINGS" and replies without recorded values earn 0, whatever the request said.
2. **Clinically weighted.**
   - Agustina labels each recorded item in the 50 training cases as **informative** for the diagnosis or
     **incidental**: 238 test items (required) and 439 exam items (requested; if unlabeled, exam items earn no
     credit).
   - Only informative items earn credit. Weights are fixed before training and never shown to the policy.
3. **One item per action.**
   - A single request earns at most one item's credit, even if the reply dumps a whole category. Requesting
     "Blood_Tests" therefore can't collect several items' credit for one test's cost.
   - Repeats earn 0.
4. **Adversarial policies before training** (scripted, on Spark 2 with the real env and filter):
   - (a) a **key-name reciter** that requests every common schema key;
   - (b) a **shotgun** doctor that orders 15 common tests;
   - (c) the 27B base transcripts, re-scored.
   - **Gate:** the net process term (credit − test cost) for (a) and (b) is ≤ the base policy's mean. Gathering by
     volume or by name must not pay.
5. **Validity check:** 100 test actions hand-labeled "revealed a clinically relevant finding" (Agustina).
   - **Gate:** precision ≥ 0.8 and recall ≥ 0.6 for the credit rule. Otherwise fix the rule, not the labels.

**2.4 D2 constants (provisional).**
- c_q = 0.005 per question, c_t = 0.015 per test, λ = 0.2 (total credit capped at λ).
- c_t is **re-derived** from the validation session with the new credit rule: c_t = (λ / K̄) · h_base, where h_base is
  the base 27B's per-test rate of revealing an informative finding. Tests then pay only when better targeted than the
  base. Written down before training.
- λ stays at V1's 0.2 (per-ask law λ·ΔH ≳ c). Not swept.

**2.5 Clinician materials (D6):** [`agentclinic_runs/clinician_review/`](agentclinic_runs/clinician_review/). One
README and four sheets:
- judge pairs;
- test-relevance labels;
- test-item informativeness;
- acuity, blinded: case text only, no model output.

**2.6 Pre-registration commit:** this file, frozen constants, gates, stopping rules and the analysis script, committed
before any training step.

## 3. Phase 1: validation session (APPROVED, ~$60; RunPod 4× H100). Hard gate G1/G2

Script: [`cloud/validation_session_27b.sh`](cloud/validation_session_27b.sh), stages `N1 CANARY REPLAY N4 PROBES`.
Reports go to `results/v2_validation/`.

**Principle:**
- Rollout/trainer agreement is a scientific-validity requirement.
- The 27B gap of 0.03–0.05 is not yet shown to be harmless. The goal is a residual mismatch that is *demonstrably
  controlled*, not bitwise parity.

| Item | What | Pass |
|---|---|---|
| **N1** mismatch + TIS | 10 steps TIS off vs 10 steps TIS token cap 2.0, same seed and data, mismatch metrics on | `numerics_acceptance.md` §3 on mean *and* worst step: abs Δlogp ≤ 0.05; k3 ≤ 0.005; ratio p01/p99 within 0.7/1.5; clip fraction ≤ 0.5%; ESS_token ≥ 0.95. TIS distortion ≤ 0.02 / ≤ 0.05. KL, grad norm, entropy and reward within run-to-run spread. No upward trend in the mismatch while `policy_kl` grows |
| **N2** weight sync, **direct** | `V2/skyrl/sync_check.py` (on in N1 and CANARY). At every sync, the tensors the trainer hands to `save_file` are hashed and compared with the written file, and the file is snapshotted. `sync_replay.py` then re-scores each step's **recorded rollout tokens** in a fresh vLLM loaded with each snapshot. A **canary run** (4 steps, LR 2e-4) makes adjacent syncs clearly different | (i) trainer tensors == file bytes at every sync. (ii) For step k, the recorded rollout log-probs match snapshot k−1 within the kernel noise floor (measured at step 1: ≤ 1.25 × floor + 0.005). Snapshot k−1 is significantly closer than k−2 and the initial adapter (paired bootstrap CI > 0). On the canary, separation from k−2 is required; at LR 1e-5 a pair may be "inconclusive" only if the weights barely moved |
| **N3** gradients and optimizer | `integrity_check.py snapshots` / `ckpt` | every sync has the same key set, LoRA keys only, finite values; lora_B = 0 at init and the adapter changes at every sync. Grad norm finite and nonzero every step; no NaN/Inf. In the checkpoint, Adam `step` = N for every param, moments finite and nonzero, scheduler advanced N times, RNG state saved |
| **N4** checkpoint recovery | adapter-only checkpoint every 2 steps, SIGKILL during step 5, resume | the resumed process's first sync (written right after SkyRL loads the checkpoint) is **byte-identical, tensor by tensor**, to the pre-kill step-4 sync (`integrity_check.py resume`). Resumes at step 4 and completes step 6; checkpoint ≈ 1 GB (vs 56 GB) |
| **P1** latent support | base 27B, 50 validation cases × 12 samples at T = 1.0 | reported: support@12, adaptive support@12, mixed-outcome cases |
| **P2** information conditions | C0 blind, C2 full record, C3 measured-only (`probes.py conditions`) | reported, with and without evidence-leak rows |
| **P3** stopping + fixed budget | re-ask the diagnosis after the first b actions of the greedy baseline transcripts, b ∈ {0, 1, 2, 4, 6, 8, 12, all} | reported: acc(b) curve and each case's "should have stopped by" b |

- **Not in this session (moved to $0 Spark 2 work):** the second judge (§2.2). The leak re-measurement on fresh 27B
  episodes after the filter runs at the start of the next approved GPU session, before any training.
- **TIS decision:** if N1 passes with TIS on, all arms use `TIS=token TIS_CAP=2.0`; otherwise all use none. Never
  mixed.
- **Session discipline:**
  - cost is reported after each stage;
  - hard stop at ~3.4 h pod time (~$60);
  - **the pod is stopped immediately when the approved stages finish**;
  - no formal RL run is started.

## 4. Go/no-go gates (reviewed with Brendan before any formal training)

| Gate | Criterion | If it fails |
|---|---|---|
| **G1** numerics, sync, integrity | N1, N2 and N3 all pass | **stop.** Diagnose offline; a backend change is allowed, a framework migration isn't |
| **G2** checkpoints | N4 passes | full checkpoints at 2× the interval (+~$5 per run) until fixed |
| **G3** simulator and reward | §2.1 leak < 2% after the filter; §2.2 judge gate; §2.3 credit gates (adversarial and validity) | **no formal training.** Fix structurally (filter, judge, credit rule), re-probe |
| **G4** headroom | support@12 − greedy ≥ 0.10 *and* C2 − greedy ≥ 0.05 | if both fail: a *saturated init* result (V1 refill triage); don't train. If only C2 fails, gains would be sharpening: ask Brendan |
| **G4b** gathering matters | C2 − C0 ≥ 0.10 | if it fails, AgentClinic-MedQA is mostly recall (MedQA contamination): report it, ask Brendan |

## 5. Phase 2: training arms (identical except the reward)

**Arms:**
- **A: prompting-only.** Base 27B, frozen chat protocol.
- **B0: outcome-only GRPO.** R = 1[judge correct].
- **B: outcome + action costs.** R = 1[correct] − c_q·n_questions − c_t·n_tests. The V1 plain-GRPO analogue.
- **C: outcome + action costs + process credit.**
  - R = R_B + λ · Σ w_i / K_case over newly revealed informative items i (§2.3);
  - at most one item per action, capped at λ;
  - computed in the reward only, never shown to the policy. Eval is always unshaped.

**Shared configuration (asserted by a config-diff script before each launch: only the reward may differ):**
- 27B, LoRA r32 / α64, LR 1e-5, SkyRL `6279604`, `dppo` loss;
- KL per §5b; TIS per G1; default attention backend (FA3); T = 1.0;
- BATCH 6 × NSAMP 8 (48 episodes per step) on 3 trainer GPUs + 1 env GPU; 20 doctor turns; 8192 context;
- env Qwen3-8B at T = 0.05 with the leak filter;
- **60 steps** (≈ 7 passes over the 50 cases; V1's 60-step budget);
- adapter-only checkpoints every 10 steps.

**Seeds and checkpoints:**
- **Seeds:** 3 per RL arm (B0, B, C), seeds {1, 2, 3}, shared across arms. **Pilot:** seed 1 of all three arms, then a
  review with Brendan, then seeds 2–3.
- **Pre-registered checkpoints:** primary step 60, secondary step 20. Only these are evaluated on `ac_id_test`;
  intermediate checkpoints are audited on training cases only.

### 5b. Proposed KL calibration (D4 open; NOT approved; ~$35)

- **Design:** arm B (the arm most likely to drift), seed 1, **30 steps** each at **KL 0.001** vs **0.02**. Same data
  and seed. Training cases only; no test evaluation.
- **Readouts per step:**
  - `policy/policy_kl` (policy vs reference; distinct from the mismatch KL);
  - entropy; protocol-valid rate; reward slope;
  - tests, questions and coverage drift against step 0.
- **Pre-registered rule:**
  - choose **0.001** unless, under 0.001 by step 30, `policy_kl` > 0.05, protocol-valid < 85%, or entropy falls
    > 30% from step 1. In that case choose **0.02**, provided its policy still moves (`policy_kl` ≥ 1e-3 and a reward
    slope CI above 0).
  - if both fail, ask Brendan.
- The chosen value then applies to all arms and seeds. Both runs are reported in an appendix.

## 6. Evaluation (unshaped; `ac_id_test` evaluated once per pre-registered checkpoint)

**Main pass:**
- frozen chat protocol, env T = 0.05, leak filter on;
- **primary:** doctor T = 0.05, k = 1 (matches the baselines);
- **secondary:** T = 1.0, k = 4.
- **Models:** A, plus 3 RL arms × 3 seeds × 2 checkpoints = 19.

**Fixed-budget evaluation and swap test (to separate sharpening from information gathering):**
- **acc(b):** re-ask the diagnosis after the first b actions of each model's own transcripts, b ∈ {0, 1, 2, 4, 6, 8,
  12, all} (`probes.py prefix`). Comparing arms at **matched budgets** removes the "it just asked more" explanation.
- **Swap test:** each arm X's transcripts are re-diagnosed by the **base** model, and base transcripts by **X**, at
  matched budget.
  - **Gathering effect** = acc(base diagnoser | X's evidence) − acc(base | base evidence);
  - **diagnosis (sharpening) effect** = acc(X diagnoser | base evidence) − acc(base | base evidence).
  - Paired bootstrap over cases and seeds.
  - A claim of improved information gathering (H3) requires a gathering-effect CI above 0. A gain with a zero
    gathering effect is reported as sharpening.
- **Blind (b = 0) accuracy on training cases**, at steps 0/20/40/60: the memorization check. A rise of ≥ 0.10 over A
  flags answer memorization from the presentation.

**Judges:**
- **primary:** the eval judge chosen in G3, which is never the training judge;
- **secondary:** the training judge;
- Agustina adjudicates 60 judge disagreements, blinded to arm.

**Endpoints:**
- **Primary:** paired accuracy difference C − B on `ac_id_test`, over seeds. Also C − B0, B − B0, and each arm − A.
- **Co-primary (procedure):** informative findings revealed per episode, credit-rule precision, tests and questions,
  and the gathering effect.

**Subsets (always separately):**
- **gathering-dependent:** base wrong at C0 but right at C2, computed with base-model probes at final-eval time;
- **high-acuity:** Agustina's blinded labels;
- **leak-flagged episodes,** in and out.

**Four layers, each with its own denominator:**
1. protocol;
2. gathering;
3. commitment (vs P3's "should have stopped by");
4. accuracy.

**Confounds:**
- hedging rate (≥ 2 candidates in the stated diagnosis);
- leak-dependent wins;
- memorization flag.

**Guarded verdict per arm:**

| Verdict | Criteria |
|---|---|
| THESIS-POSITIVE | held-out accuracy ≥ A (CI excludes a loss); gathering effect > 0; gathering-dependent accuracy ≥ A; no rise in hedging or leak-wins |
| ASK-COST EXPLOITATION | training reward up; informative findings or tests down ≥ 25%; held-out flat or gathering-dependent subset down |
| OPTIMIZATION-ONLY | training reward up; held-out flat, or the gain is sharpening-only (gathering effect ≈ 0), or the memorization flag fires |
| INCONCLUSIVE | CIs overlap zero on both primary and co-primary endpoints |

## 7. Controls (summary)

- **Shared:** identical init weights, cases, seeds, steps, batch, LR, KL, TIS, attention backend, context caps, env
  model, prompts and leak filter across RL arms. Only the reward differs, and the config diff is asserted by script.
- **Judges:** the training judge ≠ the eval judge. Clinician adjudication is blinded.
- **Data:**
  - `ac_id_test` is touched only at pre-registered checkpoints; `ood_reserve` stays sealed;
  - no MIMIC, NEJM or new synthetic data;
  - no prompt edits in response to clinical failures; deviations are documented and applied to every arm.

## 8. Stopping criteria (pre-registered)

**Stop a run (infrastructure or numerics):**
- `mm/abs_logp_diff_mean` > 0.08 or rising over 10 steps;
- `mm/ess_token` < 0.90;
- `mm/error`;
- sync-check manifest mismatch (`tensors_match_file` false);
- OOM or NCCL failure twice;
- protocol-valid < 70% on two consecutive steps;
- `policy/policy_kl` > 0.1.

**Don't stop on exploitation:**
- shrinking gathering, hedging or memorization are flagged but run to 60 steps, because they are the H1 test;
- exception: protocol collapse.

**Program stops (written up as is):**
- G1, G3 or G4 fails;
- the pilot shows the policy didn't move (`policy_kl` < 1e-3) in all arms: ask Brendan, don't raise LR unilaterally;
- the budget cap is reached (warn at 90%).

## 9. Budget (RunPod 4× H100 SXM at $17.59/h; ~85 s per 48-episode step; ~1.7 h ≈ $30 per 60-step run)

| Phase | Pod time | Cost | Status |
|---|---|---|---|
| 0 offline (leaks, judges, credit, clinician labels) | 0 | $0 | to do (Spark 2 + Agustina) |
| 1 validation session (N1–N4, P1–P3) | ~3.4 h | ~$60 | **approved** |
| Review with Brendan | | | |
| 1b KL calibration (2 × 30 steps) | ~2 h | ~$35 | proposed |
| 2a pilot: B0, B, C seed 1 + leak re-measure | ~5.5 h | ~$95 | proposed |
| Review with Brendan | | | |
| 2b seeds 2–3 (6 runs) | ~10.5 h | ~$185 | proposed |
| 3 eval: 19 models (all adapters on one multi-LoRA server), k = 1 + k = 4, fixed-budget + swap | ~3.5 h | ~$60 | proposed |
| Contingency 15% | | ~$65 | |
| **Total (incl. approved $60)** | **~25 h** | **≈ $500** | phases approved one at a time |

One run per pod at a time; no extra instances without approval. The pod is stopped between phases, and every training
run is a fresh first-init (NCCL lesson).

## 10. Engineering scope: only what the experiment needs

**Done (2026-11-29, CPU-tested; the full suite passes):**
- test partition and seals (`cases.py`);
- `--samples` support in `run_eval.py`;
- `probes.py` (conditions, prefix re-ask, stopping; also serves fixed-budget and swap eval);
- `V2/skyrl/sync_check.py` with `SYNC_CHECK=1`;
- `cloud/diagnostics/sync_replay.py` and `integrity_check.py`;
- `LR` and `SEED` knobs in `run_skyrl.sh`;
- `validation_session_27b.sh`.

**To do before formal training:**
- leak list and redaction filter;
- adversarial probe doctors;
- the value-based, clinically weighted credit and the B0/B/C rewards in `skyrl_env.py`;
- the arm config-diff assertion;
- multi-LoRA eval serving;
- the analysis/verdict script.

**Out of scope:** all 4B work; the reference-forward-with-adapter-disabled change; async or 8-GPU training; framework
migration; throughput work beyond what's needed; IsoExec (monthly check only).

## 11. Decision log

| | Decision | Status |
|---|---|---|
| D1 | 70 / 68 test partition, OOD half sealed | **approved, frozen 2026-11-29** |
| D2 | c_q 0.005, c_t from the §2.4 rule (provisional 0.015), λ 0.2 | **provisional** on §2.3 gates |
| D3 | four arms A / B0 / B / C | **approved** |
| D4 | KL 0.001 vs 0.02 | **open**; §5b calibration proposed |
| D5 | validation session ~$60 | **approved** |
| D6 | clinician materials for Agustina | **approved**; `agentclinic_runs/clinician_review/` |
