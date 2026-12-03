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
