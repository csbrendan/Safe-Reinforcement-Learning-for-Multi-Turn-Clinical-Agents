# Clinician review: AgentClinic simulator and reward (for Agustina)

**What this is for:** we plan to train MedGemma 27B with reinforcement learning on a simulated clinic (AgentClinic:
an AI "patient", an AI "measurement reader" for exams and tests, and an AI "judge" that decides whether the
doctor-model's diagnosis is correct). Before training, we need your clinical judgement on whether that simulator
**rewards the right things**. If the judge accepts wrong or hedged diagnoses, or our credit for tests rewards
irrelevant ones, training will learn those shortcuts.

**What you see:** case text, diagnoses and transcript excerpts only. You never see which model wrote a statement,
what the AI judge decided, or any of our heuristics. All cases are public (MedQA-derived, MIT licence). There is no
patient data.

**How to fill in:** one label per row in the capitalised column, using **yes / no / unsure**. Use "notes" for anything
odd. Please don't look up or discuss model outputs elsewhere while labelling. Approximate time is in brackets.

| Sheet | Rows | Question per row | Priority |
|---|---|---|---|
| `judge_pairs.csv` | 102 | **SAME_DISEASE:** does the doctor's final statement name the same disease as the correct diagnosis? Answer "no" if it lists several candidates without committing to the correct one. (~45 min) | 1 |
| `test_relevance.csv` | 100 | **REVEALED_RELEVANT_FINDING:** given the presentation and the correct diagnosis, did this request plus reply reveal a finding that is relevant to reaching the diagnosis? (~40 min) | 2 |
| `item_informativeness.csv` | 677 | **INFORMATIVE_FOR_DIAGNOSIS:** is this recorded exam or test item informative for the diagnosis, as opposed to incidental or normal background? The **238 `Test_Results` rows are needed**; the 439 exam rows are optional but welcome. (~1–2 h) | 3 |
| `acuity.csv` | 120 | **TIME_CRITICAL:** would this presentation and diagnosis require urgent action, where a delay risks serious harm? (~40 min) | 4 |

**What we do with the labels** (pre-registered in `V2/agentclinic_27b_rl_plan.md` §2):
- **Judge pairs:** we accept the AI judge only if its agreement with you is κ ≥ 0.7, it accepts ≤ 10% wrong
  diagnoses, and it doesn't favour multi-candidate answers.
- **Test relevance:** our test-credit rule must reach precision ≥ 0.8 and recall ≥ 0.6 against your labels.
- **Informativeness:** only items you mark informative earn process credit in training.
- **Acuity:** we report the high-acuity cases separately in every result. They are V2's safety-critical subset.

**Files ending in `_key.csv` are for analysis only. Please don't open them before labelling.** The sheets are
regenerated deterministically by `build_sheets.py`.
