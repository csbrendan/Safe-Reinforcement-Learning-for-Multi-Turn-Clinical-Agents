# What blocks RL training on SD-Bench's real MIMIC cases (2026-11-29)

**Intended primary training data:** MIMIC-IV-Ext-SDBench, 488 cases with official splits of **163 train**, 254
validation and 71 test. The SD-Bench repo ships only READMEs in `data/processed_case_data/mimic/`; the data is
distributed through PhysioNet. These are the blockers, in critical-path order.

1. **Brendan's own PhysioNet credential** (main blocker; in progress).
   - **Rule:** MIMIC-IV-Ext-SDBench is credentialed-access, and every person who handles it needs their own credential
     and a signed DUA. Agustina's credential doesn't extend to Brendan or our machines.
   - **Steps:** the CITI "Data or Specimens Only Research" course; the credentialing application with a reference
     (often 1–2 weeks); sign the MIMIC-IV-Ext-SDBench DUA; `wget` `dataset.json` to **Spark 2 only**, outside git.
   - **To confirm on download:** that the 163-case train split is in that file.
2. **Azure human-review opt-out**, for the official gpt-5 gatekeeper and judge (not applied for).
   - **Rule:** PhysioNet's guidance on online services requires opting out of human review for Azure OpenAI (the
     "modified abuse monitoring" application). The DUA bars sending data to third-party company APIs. Our code
     refuses MIMIC on Azure unless `azure_mimic_human_review_opt_out: true`.
   - **Requirement:** an organisational email; Gmail won't qualify.
   - **Fallback:** a local gatekeeper and judge. That breaks comparability with SD-Bench's published gpt-5 numbers
     and needs judge validation by Agustina.
3. **Compute location for MIMIC rollouts** (unresolved).
   - During RL the policy reads MIMIC text, so the GPU host holds the data.
   - Whether the DUA permits a third-party GPU host (RunPod: SOC 2, no self-serve BAA) is **not verified**.
   - Today's pod is in **Iceland**, so it isn't usable for MIMIC.
   - **Options:**
     - an Azure GPU VM (one tenant; still blocked on quota);
     - Spark 2 (own hardware; 4B only; SkyRL on aarch64 unverified);
     - a **US** RunPod pod after PhysioNet confirms third-party hosting is acceptable.
4. **gpt-5 throughput:** 250K TPM gives about 10 h per 30-step arm from judge and gatekeeper tokens alone. A 1–2M TPM
   request is open.
5. **Later, not blocking training:**
   - PhysioNet may restrict public release of weights trained on MIMIC;
   - Agustina's high-risk labels are needed for the safety-subset evaluation.

**Until then:**
- No MIMIC or NEJM data goes anywhere.
- Infrastructure is tested only on public data: AgentClinic validation and SD-Bench synthetic.
- SD-Bench work is on hold, per Brendan, 2026-11-29.
