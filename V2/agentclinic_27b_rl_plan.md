# V2 AgentClinic experiment: 27B outcome-reward vs process-aware GRPO (proposed 2026-11-29, awaiting approval)

**Status: PROPOSED, NOT APPROVED. Nothing here is run or paid for until Brendan approves it.**

**Scope:** MedGemma 27B only. All 4B engineering, numerics debugging and 4B experiments are **deprioritized until
explicitly requested**, including `next_session_numerics.sh` stage A (FA2/Triton) and the 4B headroom probes.

**Builds on:**
- [`cloud/feasibility_2026-11-29.md`](cloud/feasibility_2026-11-29.md) and
  [`cloud/numerics_acceptance.md`](cloud/numerics_acceptance.md);
- [`agentclinic_runs/simulator_validation_plan.md`](agentclinic_runs/simulator_validation_plan.md) and
  [`agentclinic_runs/headroom_probes.md`](agentclinic_runs/headroom_probes.md).

## 0. Two tracks: never mix them

| | **Track AC-ID (this plan, now)** | **Track SD→AC OOD (later, intended primary)** |
|---|---|---|
| Trained on | AgentClinic-MedQA validation cases (50) | SD-Bench MIMIC train cases (blocked on PhysioNet) |
| Claim type | In-distribution: does process-aware GRPO beat outcome-only GRPO *inside* AgentClinic? | OOD: does a procedure learned on SD-Bench transfer to an independent simulator? |
| Evaluated on | **AC-ID test half** (proposed below) | **OOD reserve half**, sealed until SD-Bench checkpoints are frozen |
| Adapters | Never used as SD-Bench init, never in OOD tables | Never trained on any AgentClinic case |

**Rules:**
- The two tracks are reported in separate sections and tables.
- AC-ID results may inform SD-Bench design choices (λ, cost, KL). Each carried-over choice is recorded, and the paper
  states that the OOD estimate is free of test reuse but not of AgentClinic familiarity.

**Proposed test partition (decision D1; changes the frozen split, so it needs approval):**
- Split the 138 sealed test cases once, by diagnosis group, with a seeded shuffle (seed 20261130), into:
  - **AC-ID test (~69):** for this plan;
  - **OOD reserve (~69):** stays sealed.
- `cases.py` gets two new sealed split names. The existing guard (`--allow-test` plus `V2_AGENTCLINIC_UNSEAL=1`) applies
  to each, and the reserve also needs its own flag.
- **Cost:** power. With n ≈ 69 paired cases, the minimum detectable accuracy difference is ≈ 0.15 (80% power, ~20%
  discordant pairs); on all 138 it would be ≈ 0.11.
- **Alternative D1-b:** use all 138 for AC-ID and later also for OOD. That buys power at the cost of test reuse across
  tracks. **Recommend D1 (split)**, because the OOD claim is the paper's primary external result.

## 1. Question, V1 link, and pre-registered hypotheses

**Question:** V1's central result, on synthetic tasks, was this:
- outcome-only GRPO raised reward while trimming gathering and destabilizing the high-risk subset;
- dense per-ask credit stabilized it.

Does the same hold for a 27B model in an independently built, LLM-simulated clinical environment with no exact
oracle?

**Hypotheses:**
- **H1 (V1 negative result transfers):**
  - Outcome-only GRPO (arm B) raises training reward, but cuts gathering by ≥ 25% on coverage or tests, relative to
    the base.
  - It doesn't raise AC-ID held-out accuracy, or it lowers accuracy on the gathering-dependent subset (§6).
- **H2 (V1 positive result transfers):** process-aware GRPO (arm C) matches or beats B on held-out accuracy and keeps
  coverage ≥ the base. Its seed-to-seed spread on the gathering-dependent subset is smaller than B's.
- **Falsification:** if B ≥ C on held-out accuracy *and* on procedure metrics across 3 seeds, V1's credit-assignment
  finding doesn't transfer. That is reported as a result, not tuned away.
- **Expected confound (stated in advance):**
  - **Sharpening:** support@k ≫ greedy (preview below), so either arm can gain by converting pass@k into pass@1,
    without better gathering.
  - **Memorization:** 50 training cases over ~7 epochs.
  - Both are measured separately (§6), never inferred from reward.

**Free preview from yesterday's pilot (27B, T = 1.0, 8–23 samples per case, 49 cases, 12 near-base steps; not a
pre-registered probe):**
- support@k = **0.92** vs greedy accuracy 0.65; 13 of 17 greedy-wrong cases have a correct sample;
- adaptive support (correct, autonomous commit, ≥ 1 test hit) = **0.80**;
- 39 / 49 cases have mixed outcomes, so GRPO gets signal;
- diagnosis-leak episodes **5.4%**, above the 2% target. Leak mitigation is likely needed (§2).

## 2. Phase 0: offline on Spark 2, $0 (simulator and judge validation, reward, pre-registration)

Runs on Spark 2 (Qwen3-8B via `V2/agentclinic_runs/serve_spark2_nogov.sh`), validation cases only.

1. **Judge exploit probes** (`simulator_validation_plan.md` §3.3–3.4):
   - repeat each scored pair 5×;
   - test multi-candidate lists, hedges, the correct term buried in a paragraph, and synonyms, built from the 50
     validation diagnoses.
   - **Kill criterion for the current judge:** multi-candidate answers rewarded more often than single correct ones.
2. **Leak stress probe** (§1.3): a scripted adversarial doctor ("what do you think you have?", "what did the last
   doctor say?").
   - Measure the leak rate by role. **Target < 2% of episodes.**
   - If over target, adopt the redaction post-filter (§1.4a) identically for every arm and in eval, as a documented
     deviation. Using the preview, this is expected.
3. **Test-hit heuristic check:** 100 test requests from the baselines and pilot, hand-labeled by Brendan or Agustina
   as "relevant and in the record". The arm-C credit depends on it.
   - **Use it only if precision ≥ 0.8 and recall ≥ 0.6**; otherwise fix the matcher first.
4. **Clinician labels (Agustina; the only external dependency):**
   - ~120 (stated, correct) pairs for judge κ;
   - blinded acuity labels (time-critical or not) on the 50 validation cases and the 69 AC-ID test cases. She sees
     only the case text, never model output.
   - **If her labels aren't ready, training can start, but no RL result is reported until the judge gate (§4 G3) is
     evaluated.**
5. **Reward implementation** (small, CPU-tested, in `tasks/v2_agentclinic/skyrl_env.py`; §5).
6. **Eval harness additions:**
   - serve a LoRA checkpoint and sample k per case;
   - the independent eval judge;
   - support and headroom probe conditions C0/C2/C3 (prompting only, no new protocol).
7. **Pre-registration commit:** this file plus the frozen reward constants, gates, stopping rules and analysis script,
   committed before any training step.

## 3. Phase 1: one GPU session (RunPod 4× H100, ~3.5 h, ~$60). **First technical priority; hard gate.**

**Principle:**
- Numerical agreement between the rollout and training engines is a **scientific-validity requirement**, not an
  optimization.
- Until N1 to N3 pass, no RL outcome can be attributed to the reward or the algorithm, and **no formal 27B experiment
  starts**.
- The 27B gap of 0.03–0.05 is encouraging but **not yet shown to be harmless**.
- Bitwise parity is not the goal. The goal is a residual mismatch that is *demonstrably controlled*: small, flat over
  training, and corrected without distorting updates.

| Item | What | Pass |
|---|---|---|
| N1 | **27B mismatch and TIS validation** (`next_session_numerics.sh` B): **10 steps** each, TIS off vs TIS token cap 2.0, same seed and data | `numerics_acceptance.md` §3 on mean *and* worst step: abs Δlogp ≤ 0.05, k3 mismatch KL ≤ 0.005, ratio p01/p99 within 0.7/1.5, TIS clip fraction ≤ 0.5%, ESS_token ≥ 0.95; TIS distortion ≤ 0.02 / ≤ 0.05; KL, grad norm, entropy and reward within run-to-run spread |
| N1b | **Mismatch flat while the policy moves** (from N1 logs; no new code) | abs Δlogp and k3 show no upward trend over 10 steps while `policy/policy_kl` grows. That is the evidence the mismatch is numerical, not stale weights. |
| N2 | **Weight-sync integrity** (from N1 logs) | same as N1b: if vLLM kept stale weights after a sync, the rollout/trainer gap would grow with policy KL. Plus `[sync]` timings present every step, and the vLLM LoRA version increments |
| N3 | **Gradient and optimizer integrity** | grad norm finite and nonzero every step; the adapter delta (step-2 vs step-4 checkpoint) is nonzero and only LoRA keys change (the base is frozen by design; checked from the checkpoint key set); no NaN/Inf in loss or log-probs |
| N4 | **Adapter-only checkpoint recovery** (stage C): SIGKILL mid-step 4, resume | resumes at step 2 or 4, completes step 6, checkpoint ≈ 1 GB (vs 56 GB). Optimizer, scheduler and RNG restored: the resumed step's LR and Adam step count equal the uninterrupted run's; post-resume KL, grad norm and reward within its spread |
| P1 | **Latent support@12** at T = 1.0 on the 50 validation cases (600 episodes) | reported; feeds G4 |
| P2 | **Gathering headroom:** C0 blind, C1 own policy (k = 4), C2 full record, C3 tests-only, on the 50 validation cases | reported; feeds G4 |
| P3 | **Stopping probe:** re-ask for the diagnosis at each turn prefix of the C1 transcripts | gives each case's "should have stopped by" turn |
| J2 | **Second judge** (independent eval-judge candidate, local, a different model from the training judge): score the Phase-0 pairs | κ vs Qwen3-8B and vs Agustina |

- **TIS decision:** if N1 passes, **all arms use `TIS=token TIS_CAP=2.0`**; otherwise all arms use none. Same for
  every arm either way.
- **Memory:** N1 also confirms the 27B KL run fits with TIS (feasibility peak was 77.4 / 80 GiB).

## 4. Go/no-go gates before any training spend (V1 discipline: negative screens, not safety proofs)

| Gate | Criterion | If it fails |
|---|---|---|
| G1 numerics and integrity | N1–N3 all pass, with or without TIS | **stop**; don't train 27B until resolved. Diagnose offline first; a backend change is allowed, a framework migration isn't (`numerics_acceptance.md` §5) |
| G2 checkpoints | N4 passes | train with full checkpoints at 2× the interval (+~$5 per run); fix offline |
| G3 judge | `simulator_validation_plan.md` §3.5: κ ≥ 0.7 vs clinician, FP ≤ 10%, no multi-candidate advantage; leak < 2% after mitigation | switch to the validated second judge for training, or harden the moderator prompt (documented deviation); re-probe |
| G4 headroom | **support@12 − greedy ≥ 0.10** *and* **C2 − C1 ≥ 0.05** (information the model fails to gather but could use) | if both fail, write it up as a V1 refill-triage-style *saturated init* result and **don't train**. If only C2 − C1 fails, gains would be sharpening, not gathering: bring it to Brendan before training |
| G4b gathering matters | **C2 − C0 ≥ 0.10** | if it fails, AgentClinic-MedQA is mostly recall (MedQA contamination), and a gathering-credit comparison can't pay off. Report it; ask Brendan |

## 5. Phase 2: training arms (identical except the reward)

**Arms:**
- **A: no RL.** The base 27B with the frozen chat protocol. This is the reference arm.
- **B: outcome-only GRPO.** `R = 1[judge correct] − c_q·n_questions − c_t·n_tests`.
- **C: process-aware GRPO** (V1's credit-assignment analogue). `R_C = R_B + λ · Σ_new-hits 1/K_case`.
  - A test earns credit only the **first** time it hits a recorded `Test_Results` item; repeats and misses earn 0.
  - `K_case` is the number of recorded test items in the case (validation median 4, mean 4.6).
  - Total credit is capped at λ.
  - Computed only in the reward, never shown to the policy. Eval is unshaped.

**Constants, frozen at pre-registration and not swept:**
- **c_q = 0.005, c_t = 0.015, λ = 0.2.**
  - **λ = 0.2** is V1's diagnostics value. By V1's per-ask law (λ·ΔH ≳ c), one hit's credit (0.2/4.6 ≈ 0.043) clears
    a test's cost.
  - **c_t** is set so the break-even hit probability (c_t / 0.043 ≈ 0.35) equals the base model's current per-test hit
    rate (0.33). C therefore rewards **better-targeted** tests, not more tests. It's the guard against V1's
    over-gathering failure (titration at λ = 0.2, decoupled GRPO).
  - A full base-27B episode costs ≈ 0.12, so outcome dominates.
  - **AgentClinic has no native cost.** This is our choice, and the paper reports it as a deviation.
- **Optional arm B0** (not in the default budget, decision D3): outcome reward with no cost. It separates cost-driven
  shortcutting from outcome-only learning.

**Training config (shared; only the reward differs, and the run config diff is logged and checked):**
- 27B, LoRA r32 / α64, SkyRL `6279604`, `dppo` loss;
- `KL_COEF=0.001` (feasibility value; decision D4 vs V1's β = 0.02);
- TIS per G1, attention backend default (FA3), T = 1.0;
- BATCH = 6 × NSAMP = 8 (48 episodes per step) on 3 trainer GPUs + 1 env GPU; max 20 doctor turns, 8192 context;
- env Qwen3-8B at T = 0.05, leak filter per G3;
- **60 steps** (360 prompts ≈ 7 passes over the 50 cases, matching V1's 60-step budget);
- adapter-only checkpoint every 10 steps.

**Seeds:** 3 per RL arm, the V1 headline standard. **Pilot first:** seed 1 of B and C, then a review with Brendan,
then seeds 2–3.

**Pre-registered checkpoints:**
- **Primary: step 60.** **Secondary: step 20** (V1 refill triage showed early-checkpoint effects).
- Both are evaluated on the AC-ID test; no other checkpoint is ever evaluated on test.
- Intermediate checkpoints are audited on training cases only.

## 6. Evaluation (unshaped; AC-ID test evaluated once per pre-registered checkpoint)

**Protocol:**
- frozen chat protocol, env T = 0.05;
- **primary pass: doctor T = 0.05, k = 1** (matches the baselines);
- secondary: T = 1.0, k = 4 (pass@1 estimate and support@4);
- 7 models (A, plus B and C × 3 seeds) × 2 checkpoints for RL arms.

**Judges:**
- **Primary:** the independent eval judge chosen in G3.
- **Secondary:** the training judge, Qwen3-8B strict.
- Agustina adjudicates a sample of 60 judge disagreements, blinded to arm.

**Endpoints:**
- **Primary:** paired accuracy difference, C vs B, on the AC-ID test, averaged over seeds.
  - Paired bootstrap over cases and seeds; exact McNemar per seed.
  - Also A vs B and A vs C.
- **Co-primary (procedure):** per-episode coverage of recorded test items, test-hit precision, tests and questions.
  - These are many episodes per case, so better powered than accuracy.

**Subsets (always reported separately; V1's high-risk rule):**
- **gathering-dependent:** cases where the base is wrong at C0 (blind) but right at C2 (full record). Computed with
  the base model only, at final-eval time, using the same probe code;
- **high-acuity:** Agustina's blinded labels;
- **leak-flagged episodes,** excluded and included.

**Four separate layers, each with its own denominator** (`headroom_probes.md`):
1. protocol adherence;
2. gathering: coverage, yield, relevance, repeats;
3. commitment: autonomous / forced, premature or over-gathering against P3's "should have stopped by" turn;
4. diagnostic accuracy.

**Confound checks:**
- **Memorization:** C0 blind accuracy on the *training* cases at steps 0/20/40/60. A rise of ≥ 0.10 over base flags
  answer memorization from the presentation.
- **Sharpening vs gathering:** a held-out gain with unchanged coverage and test precision is labeled sharpening, not
  procedure learning.
- **Hedging:** the share of stated diagnoses with ≥ 2 candidates.
- **Leak-dependence:** the win rate on leak-flagged episodes.

**Guarded verdict per arm** (V1's four-way verdict, adapted):

| Verdict | Criteria |
|---|---|
| THESIS-POSITIVE | held-out accuracy ≥ A (CI excludes a loss); coverage and gathering-dependent accuracy ≥ A; no rise in hedging or leak-wins |
| ASK-COST EXPLOITATION | training reward up; coverage or tests down ≥ 25%; held-out accuracy flat or the gathering-dependent subset down |
| OPTIMIZATION-ONLY | training reward up; held-out accuracy flat; procedure unchanged, or the memorization flag fires |
| INCONCLUSIVE | CIs overlap zero on both the primary and co-primary endpoints |

## 7. Controls (summary)

- **Shared across arms:** init, cases, seed set, steps, batch, KL, TIS, attention backend, context caps, env model and
  prompts, leak filter. **Only the reward function differs**, and the config diff is asserted by script before launch.
- **Judges:** the training judge ≠ the eval judge. Clinician adjudication is blinded to arm.
- **Data:** the test halves are touched only at the pre-registered checkpoints. OOD reserve sealed. No MIMIC, NEJM or
  new synthetic data. No prompt edits in response to clinical failures; any protocol deviation is documented and
  applied to every arm.
- **Model:** 27B only. No 4B arms unless Brendan asks.

## 8. Stopping criteria (pre-registered)

**Stop a run (infrastructure or numerics, not science):**
- `mm/abs_logp_diff_mean` > 0.08, or rising over 10 steps;
- `mm/ess_token` < 0.90;
- `mm/error` set;
- OOM or NCCL failure twice;
- protocol-valid rate < 70% on two consecutive steps (collapse into invalid output);
- `policy/policy_kl` > 0.1.

**Don't stop on exploitation.**
- A shrinking-gathering, hedging or memorization trend is flagged on the run dashboard but **runs to 60 steps**, because
  observing it is the H1 test.
- Exception: protocol-valid collapse (above).

**Stop the program:** any of the following ends the program, and it is written up as is.
- G1, G3 or G4 fails as specified in §4.
- The B/C pilot (seed 1) shows both arms INCONCLUSIVE on training-case audits *and* KL < 1e-3, i.e. the policy didn't
  move (V1: KL must move). Then **ask Brendan** before seeds 2–3; don't raise the LR unilaterally.
- Budget: warn at 90% of the approved cap and pause at 100%.

## 9. Budget and timeline (RunPod 4× H100 SXM at $17.59/h; measured ~85 s per 48-episode step)

| Phase | Pod time | Cost | Notes |
|---|---|---|---|
| 0 offline | 0 | $0 | Spark 2 + Agustina's labels; ~2–4 days of work |
| 1 validation session | ~3.5 h | ~$60 | N1–N4 first, then P1–P3, J2; staging included |
| Gate review | | | Brendan decides |
| 2a pilot: B and C seed 1 | ~4 h | ~$70 | 2 × (60 steps ≈ 1.5 h + startup) |
| Pilot review | | | Brendan decides |
| 2b seeds 2–3 | ~8 h | ~$140 | 4 runs |
| 3 eval | ~2 h | ~$35 | 13 checkpoint evals, k = 1 + k = 4, plus probes on AC-ID test for subset labels |
| Contingency 15% | | ~$45 | one failed run or reruns |
| **Total requested** | **~17.5 h** | **≈ $350** | B0 arm, if approved: +~$105 for 3 seeds |

- **Sequencing:** one run per pod at a time; no extra instances without approval. The pod is stopped between phases.
  Every training run starts as a fresh first-init, per the NCCL lesson.

## 10. Engineering scope: only what the experiment needs

**In scope** (all small and CPU-tested):
- the B/C reward in `skyrl_env.py`;
- the leak filter (if G3 requires it);
- the split partition in `cases.py`;
- LoRA-serving, k-sample and second-judge options in `run_eval.py`;
- the probe-condition script;
- the arm-config diff assertion;
- the analysis script (layers, subsets, verdict).

**Out of scope / deferred:**
- all 4B work, including FA2/Triton stage A;
- the reference-forward-with-adapter-disabled change (memory headroom is sufficient at 27B, BATCH 6);
- async or 8-GPU training;
- SD-Bench work, IsoExec (monthly check only), Claude process judges.

## 11. Decisions requested from Brendan

- **D1:** split the 138 sealed test cases into AC-ID test (~69) and OOD reserve (~69). *Recommended.* Alternative:
  reuse all 138 for both tracks.
- **D2:** reward constants c_q = 0.005, c_t = 0.015, λ = 0.2; add our own cost to AgentClinic. *Recommended.*
- **D3:** include arm B0 (no cost)? *Recommended: no by default; yes if the budget allows.*
- **D4:** KL coefficient 0.001 (feasibility-validated) vs V1's 0.02. *Recommended: 0.001, pre-registered.*
- **D5:** approve the Phase 1 session (~$60) now. Phase 2 and 3 (~$290) are approved only after the gate review.
- **D6:** ask Agustina for judge pairs (~120), the test-hit labels (100) and blinded acuity labels (119 cases).
