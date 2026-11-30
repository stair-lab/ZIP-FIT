# TMLR #10742 (`R6xyADAmh5`) Response Matrix & Draft Major Revision Cover Letter

**As of:** 11-29-2026  
**Status:** `DRAFT TEMPLATE READY — PENDING PHASE 0–4 EXECUTION (ZERO RESULTS FABRICATED)`  
**Reference Record:** [tmlr_10742_reviews_raw.md](file:///Users/brandomiranda/ZIP-FIT/experiments/09_tmlr_10742_major_revision_start_29Nov2026/openreview_tmlr_10742/tmlr_10742_reviews_raw.md) | **Execution Plan:** [REVISION_PLAN.md](file:///Users/brandomiranda/ZIP-FIT/experiments/09_tmlr_10742_major_revision_start_29Nov2026/REVISION_PLAN.md)

> [!IMPORTANT]
> Every quantitative field for future Phase 0–3 experiments below is marked `[TBD — Phase X]` intentionally. Never replace a `[TBD]` marker until that exact run finishes and passes verification.

---

## Part 1: Draft Major Revision Resubmission Cover Letter (Action Editor Yen-Chang Hsu / `qYmT`)

Dear Action Editor Yen-Chang Hsu and Reviewers (`6hRP`, `gHwi`, `Rh92`),

We thank you for your thoughtful, constructive evaluation of submission `#10742` (`R6xyADAmh5`) and for offering the opportunity to submit a **Major Revision**. We first apologize sincerely for failing to post an author response during the previous discussion window (`09-02-2026`–`10-10-2026`), and we take full responsibility for resolving every gap raised by the Action Editor and reviewers without reservation.

In preparing this revision, we conducted a thorough verification of both our experimental scripts and our theoretical explanations against every point raised by Reviewers `gHwi`, `6hRP`, and `Rh92`:

1. **Downstream Task Correctness in Main Paper & Zero Data Leakage (AE, `gHwi`):** While re-examining our earlier evaluation scripts ([ft_and_eval.py](file:///Users/brandomiranda/ZIP-FIT/experiments/rebuttals/zipfit/ft_and_eval.py#L127-L150)), we discovered that the previously reported appendix HumanEval `Pass@1`/`Pass@10` table evaluated on all `164` problems (`read_problems()`), overlapping with the `82` problems used for target selection, rather than evaluating strictly on the held-out `82`-task split. In this revision, we enforce strict, hash-verified disjoint validation/test splits (`HumanEval-Test-82` + disjoint `MBPP` for code generation, plus Lean 4 compilation `Pass@1`/`Pass@5` and semantic equivalence checks on `ProofNet` `n = 186` and `MiniF2F` `n = 244` for Autoformalization [AF]), move downstream task correctness into the main paper, and relegate target cross-entropy (CE) curves to optimization diagnostics.
2. **Multi-Seed Statistical Rigor (`gHwi`):** All headline comparisons now run across `[TBD — 3 or 5 seeds per condition]` with 95% bootstrap confidence intervals (`CI`s) and paired two-sided McNemar tests, and we remove every unverified statistical `"significantly"` claim.
3. **Corrected Lossless-Compression Interpretation & Mechanism Characterization (`gHwi`, `6hRP`):** We apologize for the erroneous claim in our earlier appendix (`99_appendix.tex`) describing higher lossless compression levels as removing information or `LZ4`/`Snappy` as lossy. We have removed those statements and added a systematic mechanistic study spanning concatenation order, symmetrization, container/header removal (`wbits=-15`, `lz4.block`), finite `32 kilobyte (KB)` sliding-window effects, sequence-length ratio bounds, and `O(N)` asymmetric target-dictionary scoring (`[TBD — Phase 0]`).
4. **Expanded Baseline Suite & Hard Within-Domain Pools (AE, `gHwi`, `Rh92`):** Both tasks now evaluate `Random selection`, `Full-pool fine-tuning (FT)`, `BM25`, character & token term frequency-inverse document frequency (`TF-IDF`), `Regex + length-band filter`, `DSIR`, `D4` (labeled explicitly as task-agnostic deduplication), target-aware pretrained dense embeddings (`bge-small` / `e5-small`), `Target Perplexity`, and `LESS` under matched token budgets on both mixed pools and **clean within-domain pools** (no C4 or WikiText distractors) (`[TBD — Phase 1–3]`).
5. **Revised Causal Language & Honest Scope Calibration (`gHwi`, `6hRP`):** We replace `"interventionally"` in observational multi-corpus regressions with controlled within-domain decile interventions and report leave-one-out (`LOO`) leverage transparently alongside Intra-set diversity/deduplication (`6hRP` W2) and full computational scaling telemetry.
6. **Structural Cleanup, Vector Figures & Expanded Broader Impact (`6hRP`, `Rh92`, `gHwi`):** We consolidate both task introductions into §2, remove the informal Zipf's-law naming digression, regenerate all figures at `≥ 300 DPI` / vector format with legible fonts, integrate future work into Discussion within the 12-page main-text budget, and expand Broader Impact to address validation-bias amplification, duplicate/memorization/licensing/contamination safeguards, and end-to-end energy accounting.

Detailed point-by-point responses to the Action Editor and each reviewer follow below.

---

## Part 2: Point-by-Point Response Matrix

### A. Response to Action Editor `qYmT` (Yen-Chang Hsu)

| AE Concern | Revision Action | Evidence Status & Placeholder |
|---|---|---|
| **Unanswered initial reviews (`0` responses posted)** | Apologize explicitly; address every single item raised by `qYmT`, `gHwi`, `6hRP`, and `Rh92` with reproducible scripts & SHA-256 manifests. | Done in plan/letter (`11-29-2026`); resubmission ready after `Phase 4`. |
| **Task performance claimed via target CE; AF lacks parse/compile/correctness; HumanEval only in appendix** | Promote Code (`HumanEval-Test-82`, `MBPP`) and AF (`Lean 4` compilation `Pass@1`/`Pass@5` + semantic equivalence on `ProofNet` & `MiniF2F`) to Main §4–§5; demote CE curves to diagnostic role. | `[TBD — Phase 2 & Phase 3]` + `[TBD — Phase 4 paper move]`. |
| **Possible test-set leakage on HumanEval** | Disclose past `n = 164` evaluation overlap transparently; publish clean disjoint `[0:82]` val / `[82:164]` test indices (`|Val ∩ Test| = 0`), fixed selection runner, and disjoint `MBPP` transfer evaluation. | Leak confirmed in repo scripts; clean manifests due `Phase 0`; clean scores `[TBD — Phase 2]`. |
| **Score unmotivated, simple/lexical/random baselines missing, polluted pools hide true signal** | Add NCD theoretical section before Algorithm 1; run `Random`, `BM25`, `Char/Token TF-IDF`, `Regex+Length`, `bge-small` kNN, `Perplexity`, & `LESS` on both noisy pools and hard within-domain pools (zero C4/WikiText). | Mechanics due `Phase 0`; baseline & within-domain runs `[TBD — Phase 1–3]`. |

---

### B. Response to Reviewer `gHwi` (Primary Methodological & Technical Critique)

| `gHwi` Concern / Request | Revision Action & Exact Technical Grounding | Status / Evidence |
|---|---|---|
| **1. Establish downstream task correctness (AF compile + semantic equivalence; HumanEval in main + disjoint code benchmark)** | Run fixed `PyPantograph` Lean 4 compilation `Pass@1`/`Pass@5` + semantic equivalence verification on `ProofNet` (`n = 186`) and `MiniF2F` (`n = 244`), plus disjoint `HumanEval-Test-82` & `MBPP` in Main §4–§5. Note: repo `lean4_utils.py` / `lean4_comp_pass_at_k.py` bugs replaced by clean unit-tested runner in `experiments/09_*/scripts/`. | Harness fix due `Phase 0`; task runs `[TBD — Phase 2–3]`. |
| **2. Resolve HumanEval split ambiguity & leakage (`82` vs `164`); release stable indices/hashes** | Explicitly confirm earlier script [ft_and_eval.py](file:///Users/brandomiranda/ZIP-FIT/experiments/rebuttals/zipfit/ft_and_eval.py#L130) used all `164` problems (`read_problems()`); enforce disjoint `n = 82` val (`[0:82]`) vs `n = 82` test (`[82:164]`) + SHA-256 index & selected-ID files. | Split manifest `[TBD — Phase 0]`; clean eval `[TBD — Phase 2]`. |
| **3. Multi-seed runs, error bars, CIs, paired statistical tests; stop bare `"significantly"`** | Re-run all conditions with `5` seeds (`2B`/QLoRA) and `3` seeds (`7B`/Full FT); report mean ± SD, 95% bootstrap CIs, & exact paired two-sided McNemar p-values; restrict `"significant"` strictly to tested `p < 0.05`. | `[TBD — Phase 2–3]`. |
| **4. Correct lossless-compression error (remove `"lossy"` / `"removes subtle information"`)** | Purge erroneous claims at [99_appendix.tex](file:///Users/brandomiranda/ZIP-FIT/paper_latex/DMLR_2026_ZipFit/99_appendix.tex#L190), [99_appendix.tex](file:///Users/brandomiranda/ZIP-FIT/paper_latex/DMLR_2026_ZipFit/99_appendix.tex#L205), [99_appendix.tex](file:///Users/brandomiranda/ZIP-FIT/paper_latex/DMLR_2026_ZipFit/99_appendix.tex#L356), and [07_conclusion.tex](file:///Users/brandomiranda/ZIP-FIT/paper_latex/DMLR_2026_ZipFit/07_conclusion.tex#L32). Replace with lossless code-length mechanics (higher compression shrinks compressed numerator ratios & alters overhead weights). | Rewrites ready; mechanics numbers `[TBD — Phase 0]`. |
| **5. Characterize mechanics (`x⊕y` vs `y⊕x`, symmetrization, headers, separators, `32 KB` window, length control, `LZ4-0` vs `gzip` title)** | Evaluate reverse concatenation, symmetrized NCD, raw `wbits=-15`/`lz4.block` headerless streams, separator tokens, fixed-byte chunking, `>32 KB` overflow breakdown, length-ratio ceiling theorem, `zstd`/`zlib` target-dictionary gain `O(N)`, and explain `gzip` vs `LZ4-0` default framing in title/intro. | `[TBD — Phase 0]`. |
| **6. Stronger diagnostic baselines (`Random`, `BM25`, lexical `n`-grams, edit distance, embedding retrieval, perplexity, `LESS`, `Full-pool FT`)** | Execute complete 12-method comparison under unified token budgets and unified hyperparameters across both Code and AF. Explicitly label `D4` as task-agnostic deduplication. | `[TBD — Phase 1–3]`. |
| **7. Harder within-domain pool + honest qualitative discussion + reproducibility logs** | Run **Tier B (Within-Domain Only, zero C4/WikiText)** pools for both Code and AF; analyze qualitative `Precision@100` honestly (explaining why short WikiText/advertising examples previously ranked top-10 via length-ratio + headers); release hardware specs, CPU/GPU times, total `N × n` count, `n`-scaling curves, HPs, & selected-ID JSONLs. | `[TBD — Phase 0–3]`. |
| **8. Remove unsupported causal `"interventionally"` phrasing** | Reframe Section 3/4 as observational multi-corpus correlation (reporting `ProofNet_Val` LOO sensitivity transparently alongside Mistral-7B `LeanDojo`), and add a controlled **within-domain, length-matched decile intervention**. | `[TBD — Phase 2–3]` + `[TBD — Phase 4]`. |
| **9. Broader Impact & tight terminology** | Expand unnumbered `Broader Impact` (target-bias amplification, near-duplicate/memorization/privacy/licensing/contamination risks + mitigation, E2E energy cost); define one exact NCD variant and distinguish `"alignment score"` as similarity heuristic. | `[TBD — Phase 4]`. |

---

### C. Response to Reviewer `6hRP`

| `6hRP` Concern / Request | Revision Action | Status |
|---|---|---|
| **W1: Theoretical motivation & primary references before Algorithm 1 (`NCD`)** | Add self-contained Motivation subsection citing Li et al. (2004), Cilibrasi & Vitányi (2005), & Jiang et al. (2023) before Algorithm 1, explaining length normalization and practical estimator approximations. | Planned `Phase 4`. |
| **W2: Disregards redundancy/overlap among high-scoring candidates** | Measure exact/MinHash 5-gram duplicate rate & `Self-BLEU` of selected sets, and add **`ZIP-FIT + MinHash/MMR diversity deduplication`** as an evaluated method (directly addressing `Pass@10` diversity gap vs. DSIR). | `[TBD — Phase 0–3]`. |
| **Harmonize duplicate AF intros (`§2.1` & `§7`) and missing Code Gen intro** | Merge both task definitions cleanly into §2 before Method; delete redundant §7 AF block. | Planned `Phase 4`. |
| **Diagram legibility (too-small font)** | Re-render all plots as high-resolution vector PDFs / `≥ 300 DPI` PNGs with minimum `10pt` labels and clean layouts. | Planned `Phase 4`. |
| **Whimsical Zipf's-law naming digression & buried Appendix H Future Work** | Remove Appendix B Zipf's-law pun; promote Future Work + Limitations into Main Discussion/Conclusion within 12-page guideline. | Planned `Phase 4`. |

---

### D. Response to Reviewer `Rh92`

| `Rh92` Request | Revision Action | Status |
|---|---|---|
| **Add naive Random selection baseline in main experiment** | Include multi-seed `Random` selection (and `Full-Pool FT`) across both main Code and AF experiments on Tier A and Tier B pools. | `[TBD — Phase 1–3]`. |
| **Improve figure resolution & fix overlapping/out-of-bounds text** | Re-export all figures using a unified script with clean margins, legible fonts, zero text overlaps, and visual rendering inspection. | Planned `Phase 4`. |
