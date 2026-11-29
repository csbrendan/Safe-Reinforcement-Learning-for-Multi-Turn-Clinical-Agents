# Does 27B gather more relevant information, or just more? (preliminary, 2026-11-29)

**Data:** the 50-case validation baselines, chat protocol, k = 1 (`artifacts/2026-11-29/baselines/`). The measures
are **heuristics**: a test "hits" if its name overlaps a key in the case's `Test_Results`; coverage is the share of
the case's top-level `Test_Results` categories named by any requested test. Neither is validated yet
(`simulator_validation_plan.md` §2).

| Measure | 4B chat | 27B chat |
|---|---|---|
| Tests requested (total over 50 cases) | 54 | 228 |
| Per-test hit rate (matches a recorded test) | 0.35 | 0.33 |
| Per-test "NORMAL READINGS" rate | 0.13 | 0.14 |
| Mean coverage of the case's `Test_Results` categories (n = 47 cases with tests) | **0.14** | **0.54** |
| Tests per case: correct / incorrect episodes | 1.1 / 1.1 | 4.4 / 4.9 |
| Questions per case: correct / incorrect episodes | 13.3 / 16.1 | 10.8 / 11.7 |
| Cases correct only for 27B | — | 21 (27B mean test hits there 1.86; 4B tests there 1.29) |

**Reading (hypothesis, not a result):**
- Per action, 27B is **not more targeted**: its test hit rate and its "normal readings" rate match 4B's.
- Its advantage looks like **broader gathering**: 4× the tests, so 4× the coverage.
- Within 27B, test count doesn't separate correct from incorrect episodes.
- The 4B's extra questions on incorrect episodes (16 vs 13) fit rote questioning that doesn't converge.

**What would change this:**
- validated relevance labels;
- question-level information yield;
- a matched-budget comparison (`headroom_probes.md` probe 4).

It also matters for RL: if RL makes 27B gather *less* (cheaper episodes) without losing accuracy, that is efficiency.
If accuracy drops on hard cases, it is V1's exploit pattern.
