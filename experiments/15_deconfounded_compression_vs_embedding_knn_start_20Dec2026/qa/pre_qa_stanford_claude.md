95 shows agreement with another scorer, not quality. It becomes circular if BGE is later treated as the semantic gold standard.
  - The OLS fit is in-sample on the whole pool and extrapolates at the tails.

- **(b3) Power, variance and multiplicity.** Seeds vary only training noise, because selection is deterministic.
  - With 186 test problems, the binomial standard error at a 20% pass rate is about 2.9 percentage points (pp) per run. Paired comparisons help but will not rescue small effects.
  - 10 arms give 45 pairwise comparisons.
  - The Qwen3.6-27B judge is the same model family as the Qwen2.5-7B student. That is a correlated-bias risk, and the judge may be unvalidated.

- **(b4) Leakage and apples-to-apples drift.** The dictionary and the BGE reference are built from `target_valid`.
  - The pool likely contains near-duplicates of test statements (Mathlib/ProofNet# overlap). A 100-token median suggests the dictionary arm may favor import/header boilerplate.
  - Reference-set size and aggregation (concatenation versus top-10 mean) differ across scorers, so "scorer" is confounded with aggregation.
  - If Exp 13 and Exp 15 differ in commit, tokenizer (the one used for "tokens" versus the one used for training), packing, judge version or run date, the comparison is not apples-to-apples.

- **(c1) Pre-register now, before results.** Commit the analysis plan and its hash in `aggregate15/results.md`.
  - Primary contrasts: `zstd_dict_gain` vs `zstd_dict_lenstrat`; raw gzip vs `ncd_ols_resid` (and vs a gzip length-stratified arm if Exp 13 has one); each new arm vs length-matched random.
  - Label everything else exploratory, with Benjamini–Hochberg false-discovery-rate (BH-FDR) control. [p 9/10]

- **(c2) Add length-matched random controls.** Match the selected-set length histograms of `zstd_dict_gain` and `ncd_ols_resid`. That is 2 arms × 3 seeds, and scoring is nearly free. If budget is tight, do the 100-token profile first. [p 8/10]

- **(c3) Add a per-arm selection-diagnostics table.** It should cover median/IQR and KS versus random, document count, near-duplicate rate (MinHash), boilerplate/header-only share, and Mathlib namespace coverage. Add a Jaccard overlap matrix across all arms.
  - Add the maximum similarity to the 186 test statements. Re-evaluate with contaminated problems excluded as a sensitivity check.
  - Run a selection-stability check: re-select under dictionary seeds, `target_valid` split-halves and 80% pool subsamples. [p 8/10]

- **(c4) Statistics.** Use a paired bootstrap over the 186 problems, clustered over seeds, with 95% confidence intervals (CIs).
  - Report k/186 counts and per-seed values, not just means.
  - Do not rank arms whose CIs overlap, and state effects in problems gained.
  - Make deterministic Lean compile pass the primary metric, with the judge as secondary. Validate the judge against human labels on 50–100 samples and note the same-family caveat. [p 9/10]

- **(c5) Add an apples-to-apples audit table.** List commit hash, tokenizer, exact token budget, packing, learning rate and epochs, data-order seed, harness and judge versions, and dates. Rerun one Exp 13 arm (or base) inside the Exp 15 batch as a drift canary. [p 9/10]

- **(c6) Wording guardrails.** Reserve "length-stratified" for `lenstrat` only. Report pool-level rho together with the selected-set KS and median length.
  - Do not present BGE agreement as validity.
  - For cost, state what was timed (dictionary training, C_raw, I/O, per-document or total, CPU or GPU, hardware). The 0.98s CPU versus 155.7s GPU comparison is otherwise unfair.
  - If `embedding_knn` wins, note that it uses a pretrained 110M-parameter model against a 52KB dictionary, so "semantic beats compression" is a scale confound. [p 7/10]

- **(c7) Pre-specify decision rules and null reporting.** Claim that length bias drives ZIP-FIT's deficit only if the within-scorer `lenstrat` minus raw CI excludes 0 for at least 2 scorers. Otherwise say length is not the sole driver. Write the null-result narrative now so the story is not chosen after the data arrive. [p 8/10]

**TLDR-end:** [ZIP-FIT Exp 15: pre-training Reviewer 2 critique] GO WITH CHANGES. Main risks are confounded length and document-count profiles, a non-neutral `ncd_ols_resid`, low power across 45 comparisons, and leakage or drift. The fixes are length-matched random arms, a pre-registered contrast list, a diagnostics table and a drift canary. This is based on your summary only, not the repo.
