# Headroom and latent-support probes for 4B and 27B on AgentClinic (proposed 2026-11-29)

**Status:** proposed, not run. These are V1's two gates (demonstrability / BC-gap and latent support), adapted to a
benchmark with no exact oracle. As in V1 they are **negative screens**: passing them doesn't mean plain GRPO will be
safe. **Validation cases only.**

## Why

- **4B:** the 2026-11-29 baselines show V1's failure pattern: rote questions, rare tests, commits only on the forced
  final turn. That suggests headroom, *if* the 4B can sample good procedures.
- **27B:** it already gathers broadly (tests in 100% of cases, 82% autonomous commits) and scores 0.64. That suggests
  **less headroom**. V1's refill-triage lesson: a strong init can leave RL little to improve, or RL can trim gathering
  and erode it.
- **Goal:** we need both numbers before spending on training.

## Probe 1: latent support@k (does the init policy ever produce a good episode?)

- **Setup:** k = 12 samples per validation case at the training temperature (1.0), frozen chat protocol, for 4B and
  27B.
- **Metrics:**
  - **support@12:** the share of cases with ≥ 1 correct episode;
  - **adaptive support@12:** the share of cases with ≥ 1 correct episode that also used ≥ 1 relevant test (validated
    hit) and committed autonomously. A correct guess after a forced commit does not count.
- **Readout:**
  - support@12 well above greedy accuracy means RL has behaviour to reinforce;
  - adaptive support much lower than support means correct answers mostly come without real gathering, which is the
    exploit risk.
- **Cost:** 50 × 12 × 2 models = 1,200 episodes. On RunPod 4× H100 that's ~10–15 min of pod time; for 4B, Spark 2
  also works (~hours, free).

## Probe 2: gathering headroom (does information change the answer?)

There is no exact oracle, so V1's BC-gap becomes a **counterfactual information value**:

| Condition | What the doctor gets | Measures |
|---|---|---|
| C0 blind | Presentation only, must diagnose at turn 1 | The prior (no gathering) |
| C1 own policy | The normal episode | Baseline |
| C2 full record | Presentation plus all `Patient_Actor` history and all `Test_Results`, then diagnose | A ceiling given perfect gathering |
| C3 tests only | Presentation plus all `Test_Results` | The value of tests vs history |

- **Headroom ≈ acc(C2) − acc(C1); gathering value ≈ acc(C2) − acc(C0).**
  - Large C2 − C1: the model knows how to use information it fails to gather. That's RL's opportunity.
  - Small C2 − C0: information barely helps, the benchmark is mostly recall, and RL on gathering can't pay off. That's
    V1's titration lesson.
- **Caveat:** C2 and C3 are prompting conditions, not protocol runs. They bound the headroom; they aren't arm results.

## Probe 3: commitment and stopping

- For each case, find the earliest turn by which the evidence needed for the diagnosis has been revealed. Proxy: the
  first turn after which the C2 answer is reproducible with the transcript so far.
- Compare that with the model's actual commit turn:
  - committing much later is over-gathering (4B: forced commits);
  - committing earlier is premature.
- This gives a per-case "should have stopped by" turn without an oracle.

## Probe 4: relevance of gathering (27B vs 4B)

Preliminary result (`gathering_analysis.md`): per test, 27B is no more targeted than 4B (hit rate 0.33 vs 0.35,
"normal readings" 0.14 vs 0.13). It orders 4× as many tests, so it covers far more of the case's result categories
(0.54 vs 0.14).

**To separate "more" from "better":**
- (a) validated relevance labels for tests (the simulator plan §2) and for questions (does the answer carry
  case-specific content? Clinician or LLM-assisted pre-screen);
- (b) **information yield per action** = relevant findings per question or test;
- (c) matched-budget comparison: truncate each 27B episode to the 4B's action count, then re-ask for the diagnosis
  (C1 at a fixed budget).

## Analysis separation (applies to all V2 reporting)

Report four layers separately, each with its own denominator:
1. **Protocol adherence:** completion, role violations, valid tags.
2. **Gathering:** coverage, yield, relevance, repeats, tests.
3. **Commitment:** autonomous / forced / none; premature / over-gathering vs probe 3.
4. **Diagnostic accuracy:** unconditional, and given valid protocol.

A gain in layer 1 must never be read as a gain in layer 4, and layer 4 isn't clinical safety.
