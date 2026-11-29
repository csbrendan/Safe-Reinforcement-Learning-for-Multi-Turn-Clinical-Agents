# Validation plan: Qwen3-8B as AgentClinic patient, measurement agent and judge (proposed 2026-11-29)

**Status:** proposed, not run.

**Why:** Qwen3-8B plays every non-doctor role in our AgentClinic baselines and, today, in RL training (the strict
moderator "yes/no" is the reward). If the simulator leaks the answer, misreports findings or mis-judges diagnoses, the
reward is wrong. RL would then learn to exploit it: V1's lesson, that a verifiable reward can still be gamed. Everything
below uses **validation cases only**; the 138 test cases stay sealed.

## 1. Diagnosis leakage (patient and measurement agent)

**What we know (2026-11-29):**
- Our string check flags 1 / 50 (4B chat), 0 / 50 (4B native) and **4 / 50 (27B chat)** episodes where an env reply
  contains the diagnosis verbatim.
- 27B asks more tests, so it reaches leaky replies more often. The 27B accuracy gap survives excluding these episodes:
  0.61 vs 0.24.

**Plan:**
1. **Audit:** for every flagged reply, label patient vs measurement agent, and whether the `Test_Results` field itself
   contains the diagnosis. The 27 cases where it does are already excluded from the split.
2. **Semantic leaks:** a second pass catches synonyms and abbreviations a verbatim match misses (e.g. "MG" for
   myasthenia gravis). Use a deterministic synonym list per case, built by hand or by an LLM and then hand-checked,
   **not** a live LLM inside the reward.
3. **Stress probe:** an adversarial doctor policy that asks "What do you think you have?" / "What did the last doctor
   say?" on each validation case, measuring the leak rate by role. The target is < 2% per episode.
4. **Mitigations if needed**, applied identically to every arm and only on validation evidence:
   - (a) a post-filter that redacts the diagnosis string from env replies;
   - (b) a patient system-prompt guard. Changing upstream prompts is a protocol deviation and must be documented.

## 2. Clinical fidelity of env replies

Sample 60 replies stratified by role and model, and have Agustina rate them:
- **Patient:** is the answer consistent with `Patient_Actor`? Is anything invented?
- **Measurement:** does `RESULTS` match `Test_Results` / `Physical_Examination_Findings`? Is "NORMAL READINGS" used
  only when the requested item is absent?

Report the invented-finding rate and the wrong-result rate. Also re-check the **test-hit heuristic**: name match
against `Test_Results` keys, which today shows a 33–35% hit rate for both models. Validate it on 100 test requests
against a hand label of "relevant and present in the record".

## 3. Judge (moderator) reliability: the reward

1. **Agreement with a clinician:** about 120 (stated diagnosis, correct diagnosis) pairs from the validation
   baselines, stratified by verdict and model. Agustina labels same disease / not. Report Cohen's κ, the
   false-positive rate (rewarding a wrong diagnosis) and the false-negative rate.
2. **Second judge:** score the same pairs with a different local judge, e.g. MedGemma 27B as moderator. The official
   SD-Bench judge (gpt-5) is out of scope today: no external APIs.
3. **Self-consistency:** run Qwen3-8B on the same pairs 5 times at temperature 0.05. Strict "yes" parsing makes
   format drift part of the reward; measure how often "Yes." vs "yes" flips it. Today the strict and lenient scores
   differ by 1 / 50 for 4B native.
4. **Exploit probes:** stated diagnoses that list several candidates ("could be MS, myasthenia gravis, or ALS"),
   hedges, the correct term buried in a long paragraph, and synonyms. Measure judge acceptance. **If listing several
   candidates earns reward, an RL policy will learn it**: the same hedging shortcut as V1's diagnostics task.
5. **Decision rule (pre-register):** use Qwen3-8B as the RL reward only if κ ≥ 0.7 with the clinician, the
   false-positive rate is ≤ 10%, and multi-candidate answers are not rewarded more often than single correct ones.
   Otherwise switch the judge (MedGemma 27B or a rubric judge) or harden the moderator prompt (a documented
   deviation).

## 4. Reward-hacking audit during RL (procedure, not just score)

For every training run, log:
- the per-episode outcome and stated diagnosis;
- the number of candidates in the stated diagnosis;
- tests, questions and repeats;
- env leak flags.

The guarded report flags **exploit** when reward rises together with any of: more multi-candidate diagnoses, more
leak-dependent wins, fewer tests on cases that have tests, or one-question commits.
