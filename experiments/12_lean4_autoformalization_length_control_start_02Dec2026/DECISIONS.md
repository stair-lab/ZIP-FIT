# Exp 12 decisions (frontier-model consensus, per Brando's 12-02-2026 9:17 PM rule)

Each entry records the question, each model's answer, and the consensus taken. The full prompt and replies are in `decisions/`.

## D1 (12-02-2026 ~21:50 PST): which single next experiment after Exp 11's NOT SUPPORTED verdict?

**Options:** (A) Lean 4 AF compile pass@k with length controls; (B) MBPP+ second code benchmark; (C) second model on HumanEval-B; (D) length-controlled ZIP-FIT on code.

| Model (lane) | Choice | Key design detail it insisted on |
|---|---|---|
| GPT-6 Astra via Vals Codex (lane 1) | **A** | Compile-with-`sorry` checks elaboration only. Preregister a blinded, method-balanced semantic check against the intended statement, and decontaminate ProofNet-test against every pool source. |
| Claude via Vals Claude (lane 2) | **A** | Short or trivial statements compile easily, so a length-selected model can inflate compile pass@k. Report output-length stats, add an open-weight fidelity check, and keep matched budgets. |
| Gemini via agy / Google plan (lane 15) | **A** | Never report `:= by sorry` compilation alone. Use fixed headers, a decontaminated NL-FL pool, and an open-weight semantic check on compiling outputs. |
| Stanford Claude (lane 4) | n/a | Unavailable: login expired ("reached its time limit and cannot be renewed"). |

**Consensus (3/3): A.** Primary metric = faithful@1 (compiles AND a blinded open-weight judge says faithful). Compile@k is secondary, and output length is reported. D was partly covered already: Exp 11's `zipfit_sym_gzip_l6` is length-residualized and scored at the random level.

## D2 (12-03-2026 ~03:00 PST): review of the Exp 12 write-up, and how to handle the failed Lean negative control (`neg3` compiles via autoImplicit)

**Questions:**
- Q1: Is NOT SUPPORTED correctly derived from §6?
- Q2: (a) disclose only, (b) disclose plus an `autoImplicit false` post-hoc sensitivity analysis, or (c) declare compile@k invalid?
- Q3: What must be fixed?
- Q4: Should it be committed?

The prompt is in `decisions/D2_review_prompt.txt` and the replies are in `decisions/D2_*_reply.txt`.

| Model (lane) | Q1 | Q2 | Q4 | Main fixes |
|---|---|---|---|---|
| GPT-6 Astra via Vals Codex (lane 1) | YES | **(b)** | COMMIT AFTER FIXES | Report Holm p for random (0.168). "Recovers most" is wrong (47% on faithful@1). Treat the null as a null, not equivalence. "Equally for all methods" is untested. 96.8% is not a ceiling. Judge controls are coarse. Spot-check scope. DSIR wording. Seed-conditional CIs. |
| Claude via Vals Claude (lane 2) | YES | **(b), keeping (a)** | COMMIT AFTER FIXES | Same items 1–3, plus: problem-only bootstrap, no near-miss judge control, cite the diagnostic sources, Mathlib drift is a hypothesis, 4,656 includes controls, state that ZIP-FIT isn't the best selector, and the auto report's "§5" label should be §6. |
| Gemini via agy (lane 15) | not asked | — | — | Skipped to save time. The two lanes agreed on every question. |

**Consensus (2/2):**
- The verdict stands as preregistered.
- Apply every fix listed above. All are applied in `results.md`.
- Run the `autoImplicit false` recompile on every candidate or control that compiled. It is labeled post hoc and cannot change the preregistered verdict (`qa/autoimplicit_sensitivity.py`, CPU only on SNAP).
- Near-miss judge controls are deferred to future work and noted as a limitation.
