# TMLR #10742 (`R6xyADAmh5`) Major Revision Plan — Path to Acceptance

**As of:** 11-29-2026  
**OpenReview Record:** [tmlr_10742_reviews_raw.md](file:///Users/brandomiranda/ZIP-FIT/experiments/09_tmlr_10742_major_revision_start_29Nov2026/openreview_tmlr_10742/tmlr_10742_reviews_raw.md) | [tmlr_10742_reviews.json](file:///Users/brandomiranda/ZIP-FIT/experiments/09_tmlr_10742_major_revision_start_29Nov2026/openreview_tmlr_10742/tmlr_10742_reviews.json)  
**Critical Baseline Assessment:** [hypothesis_critical_verdict.md](file:///Users/brandomiranda/.gemini/antigravity/brain/4a28f713-c376-4989-b08f-710c4cd3f848/hypothesis_critical_verdict.md)  
**Code Baseline:** `main @ 927479586e31b4828c4c6d485e760b53f4fb4192` ([zipfit.py](file:///Users/brandomiranda/ZIP-FIT/zip_fit/zipfit.py) hardened at `4ba8d4c`)  
**Archived Submission Preservation:** Do NOT alter [DMLR_2026_ZipFit](file:///Users/brandomiranda/ZIP-FIT/paper_latex/DMLR_2026_ZipFit/00_dmlr_zipfit.tex), [TMLR_2026_ZipFit](file:///Users/brandomiranda/ZIP-FIT/paper_latex/TMLR_2026_ZipFit/00_tmlr_zipfit.tex), [01_dmlr_submission](file:///Users/brandomiranda/ZIP-FIT/experiments/01_dmlr_submission/README.md), or [03_tmlr_submission](file:///Users/brandomiranda/ZIP-FIT/experiments/03_tmlr_submission/README.md). Build the revised manuscript in a new directory `paper_latex/TMLR_2026_ZipFit_v2/`.

---

## 1. Executive Diagnosis & TMLR Acceptance Strategy

### Why Paper #10742 Was Rejected (and Why It Is Explicitly Recoverable)
Action Editor (AE) Yen-Chang Hsu (`qYmT`) rejected Transactions on Machine Learning Research (TMLR) `#10742` with an explicit **Resubmission of Major Revision** pathway (*"The authors may consider submitting a major revision at a later time"*). Crucially:
- **4/4 agreement on audience interest (`Yes` from AE `qYmT`, Reviewer `6hRP`, Reviewer `gHwi`, Reviewer `Rh92`):** Every reviewer agreed that an ultra-cheap, embedding-free, target-aware selection heuristic interests the TMLR readership.
- **Zero author replies were posted (`07-22-2026` submission -> `09-02-2026` reviews -> `10-10-2026` AE decision):** `6hRP` initially answered `Yes` on claims-vs-evidence before shifting to `Leaning Reject` during silent discussion; `Rh92` answered `Yes` with minor requests; `gHwi` wrote the comprehensive `No` review that drove the AE's three core gaps:
  1. **Cross-entropy (CE) loss used as proxy for task success** (no Lean 4 parse/compile/equivalence metric for Autoformalization [AF]; HumanEval `Pass@k` buried in the appendix).
  2. **Potential HumanEval selection/test leakage** (`82`-example target split vs. `164`-problem Table 1 evaluation ambiguity).
  3. **Unmotivated Normalized Compression Distance (NCD) score, flawed lossless-compression claims, noisy web-polluted pools, and missing simple/embedding baselines**.

### Convergence With Our Independent Critical Evidence Check
Our pre-revision technical check ([hypothesis_critical_verdict.md](file:///Users/brandomiranda/.gemini/antigravity/brain/4a28f713-c376-4989-b08f-710c4cd3f848/hypothesis_critical_verdict.md)) independently confirmed that Reviewer `gHwi`'s concerns are empirically real — not nitpicks:
- **HumanEval leakage IS present in repo evaluation scripts:** [ft_and_eval.py](file:///Users/brandomiranda/ZIP-FIT/experiments/rebuttals/zipfit/ft_and_eval.py#L127-L150) and [ft_and_eval2.py](file:///Users/brandomiranda/ZIP-FIT/experiments/playground/old/ft_and_eval2.py#L186-L209) evaluate `problems = read_problems()` across all `n = 164` tasks, and Table 1/Figure 8 percentages (`15.24% = 25/164`, `9.14% = 15/164`, `11.58% = 19/164`, `18.06% = 889/4920`) confirm 50% overlap with the `n = 82` validation target.
- **Full Fine-Tuning (FT) margins are inside noise and Data Selection via Importance Resampling (DSIR) leads `Pass@10`:** On `Gemma2-2B`, `+0.80 percentage points (pp)` vs. Low-rank gradiEnt Similarity Search (`LESS`) and `+0.88 pp` vs. DSIR (`z_ind = +0.19` / `+0.21`) fall well within binomial sampling error, while DSIR beats ZIP-FIT on `Pass@10` (`44.27%` vs. `41.78%`).
- **Length-ratio ceiling dominates across length tiers:** Live checks via [zipfit.py](file:///Users/brandomiranda/ZIP-FIT/zip_fit/zipfit.py#L244-L250) on `ProofNet_valid` (`n = 185`, median `155 B`) show matched-length `ProofNet_test` (`0.3005`) > `MiniF2F_test` (`0.2533`) > `Short_prose` (`0.1822`), whereas `2.4 kilobyte (KB)` concatenated `ProofNet_test` theorems drop to `0.0698` (`2.61x` below unrelated short prose), explaining why `9/10` printed top code selections in [99_appendix.tex](file:///Users/brandomiranda/ZIP-FIT/paper_latex/DMLR_2026_ZipFit/99_appendix.tex#L283-L292) are non-Python text or other languages (`7/10` non-Python; `9/10` lacking function bodies).
- **Mistral-7B interventional regression (`R² = 0.7513`) depends on one high-leverage point:** Dropping in-split `ProofNet_Val` (`h = 0.746`, Cook's `D = 4.724`) collapses leave-one-out (`LOO`) `R²` to `0.1868` (`p = 0.4673`, non-significant [n.s.]).

### Core Strategic Principle for TMLR Acceptance
TMLR evaluates **claims-supported-by-evidence** and **audience interest** — it does **not** require a novelty miracle or universal victory over neural retrievers. As `gHwi` explicitly noted: *"A careful study could also be valuable even if compression similarity ultimately behaves mainly as a strong lexical or local-pattern baseline."* Therefore, our plan fixes every experimental defect **and** keeps claims modular across three pre-committed empirical outcomes (`Phase 4`).

---

## 2. Complete 16-Item Complaint-to-Execution Traceability Matrix

| ID | Source (`AE` / Reviewer) | Core Complaint / Requirement | Phase | Concrete Action & Verification Artifact | Acceptance / Pass Criterion |
|---|---|---|---|---|---|
| **`C1`** | `AE qYmT`, `gHwi` | Downstream task correctness missing in main text (AF has CE only; HumanEval only in appendix) | `Phase 2–4` | Promote decontaminated HumanEval + disjoint `MBPP` `Pass@1`/`Pass@10` into main §4/§5; run Lean 4 PyPantograph compilation `Pass@1`/`Pass@5` + semantic equivalence check on `ProofNet` test & `MiniF2F` test; move CE curves to diagnostic role | Both domains report execution/verifier task metrics in main paper with exact prompt templates |
| **`C2`** | `AE qYmT`, `gHwi` | HumanEval validation/test split ambiguity & 50% leakage (`n = 82` vs `164`) | `Phase 0–2` | Fix `read_problems()` bug; define disjoint `n = 82` val (`[0:82]`) and `n = 82` held-out test (`[82:164]`) + disjoint `MBPP` (`[0:82]` val / held-out test split); publish deterministic SHA-256 index & selected-ID manifests | Zero task-ID overlap (`|Val ∩ Test| = 0`) enforced by automated assertion in evaluation runner |
| **`C3`** | `gHwi` | Zero seeds, CIs, error bars, or statistical tests despite `"significantly"` wording | `Phase 2–3` | Run `5` seeds for `2B`/4-bit Quantized Low-Rank Adaptation (`QLoRA`) and `3` seeds for Full FT / `7B`; report mean ± SD, 95% bootstrap confidence intervals (`CI`s), and paired McNemar two-sided p-values; purge unsupported `"significantly"` | Every headline comparison carries uncertainty intervals + exact paired p-values |
| **`C4`** | `gHwi` | Conceptual error: claiming lossless compressors lose information / `LZ4` & `Snappy` are lossy | `Phase 0, 4` | Remove erroneous statements in [99_appendix.tex](file:///Users/brandomiranda/ZIP-FIT/paper_latex/DMLR_2026_ZipFit/99_appendix.tex#L190), [99_appendix.tex](file:///Users/brandomiranda/ZIP-FIT/paper_latex/DMLR_2026_ZipFit/99_appendix.tex#L205), [99_appendix.tex](file:///Users/brandomiranda/ZIP-FIT/paper_latex/DMLR_2026_ZipFit/99_appendix.tex#L356), and [07_conclusion.tex](file:///Users/brandomiranda/ZIP-FIT/paper_latex/DMLR_2026_ZipFit/07_conclusion.tex#L32); explain code-length estimators (`LZ77` window, block headers, entropy coding) cleanly | Zero claims of information loss in lossless compression; mechanics tested in Phase 0 |
| **`C5`** | `gHwi` | Compression mechanics uncharacterized (order, symmetrization, headers, separators, `32 KB` window, length bias, `gzip` title vs `LZ4-0`) | `Phase 0` | Run systematic ablations on `x⊕y` vs `y⊕x` vs mean symmetrized NCD, raw deflate (`wbits=-15`) / `lz4.block` header-free, separators (`""`, `"\n"`, `"\x00"`), length normalization / truncation, `>32 KB` sliding-window degradation, **asymmetric target-dictionary `zstd`/`zlib` compression `O(N)` gain**, and document why paper keeps general NCD framing while highlighting `LZ4-0` fast mode | All mechanics variants scored on AF & Code selection; length-bias ceiling + dictionary fix quantified cleanly |
| **`C6`** | `AE qYmT`, `gHwi`, `Rh92` | Missing baseline suite (`Random`, Full-pool FT, lexical/BM25, TF-IDF, regex, edit, dense embeddings, perplexity, consistent `LESS`) | `Phase 1–3` | Benchmark **identical** budgets on both tasks across: `Pre-trained Base`, `Random`, `Full-Pool FT`, `BM25`, `Char 4-gram TF-IDF`, `Token TF-IDF`, `Regex+Length filter` (`def \w+\(` / `theorem `), `MinHash/Edit similarity`, `DSIR`, `D4` (explicitly labeled task-agnostic), `BAAI/bge-small-en-v1.5` & `intfloat/e5-small-v2` cosine kNN, `Target Perplexity`, `LESS`, and `ZIP-FIT` variants | Unified baseline table across both Code & AF with matched tokens, steps, and LR |
| **`C7`** | `AE qYmT`, `gHwi` | Source pools mix in C4 & WikiText (`10k` each), making coarse domain filtering trivial | `Phase 1–3` | Add **two-tier evaluation pools** on both benchmarks: **Tier A (Noisy Mixed Pool)** preserving C4/WikiText robustness AND **Tier B (Hard Within-Domain Pool)** removing C4/WikiText completely (`Python-only` docstrings/Alpaca/MBPP/Stack for Code; `Lean/Math` Proof-Pile/LeanDojo/Algebraic-Stack for AF) | Selector separation tested cleanly when trivial non-code/non-math prose is absent |
| **`C8`** | `gHwi` | Causality & confounders in §3/§4 (`"interventionally"` vs confounded heterogeneous corpora) | `Phase 2–4` | Rename section to observational alignment correlation; include omitted `LeanDojo` consistently on Mistral-7B alongside transparent LOO diagnostics (`h`, Cook's `D`); add a **controlled within-domain decile intervention** matching corpus origin and sequence byte length | True within-domain score stratification free of corpus-identity confounding |
| **`C9`** | `6hRP` W1 | No theoretical motivation or citation before Algorithm 1 (`NCD`) | `Phase 4` | Add rigorous Motivation subsection before Algorithm 1 citing Li et al. (2004), Cilibrasi & Vitányi (2005), & Jiang et al. (2023), defining NCD properties, exact concatenation variant once, and estimator caveats (`subadditivity`, symmetry violations, length ratio) | Reader sees full theoretical derivation & limitations before Algorithm 1 |
| **`C10`** | `6hRP` W2, `gHwi` | Near-duplicate amplification ignores diversity (also hurts `Pass@10` vs DSIR) | `Phase 0–3` | Quantify intra-set redundancy (`Self-BLEU`, exact/MinHash 5-gram duplicate rate, compression ratio) across top-`1M` subsets; evaluate **ZIP-FIT + MinHash / Maximal Marginal Relevance (`MMR`) deduplication** to recover `Pass@10` diversity | Diversity metrics reported alongside an explicit dedup-augmented ZIP-FIT row |
| **`C11`** | `gHwi` | Unaddressed noisy qualitative examples (`music`, `stock photos`, `theatre`) + table row mismatch (`10` vs `20`) | `Phase 0, 4` | Fix caption (`top 10`) or print true top 20 with source provenance; measure Precision@100 (`% valid Python AST` / `% valid Lean`) before & after length normalization / target-dictionary scoring; discuss surface length failures openly | Honest quantitative contamination rate (`Precision@100`) & failure-mode discussion |
| **`C12`** | `gHwi` | Incomplete compute, scaling & reproducibility metadata + hyperparameter mismatch across scripts | `Phase 0–3` | Log CPU/GPU hardware specs, library versions (`zlib`/`gzip`/`lz4`/`zstd`), worker count, total `N × n` pairs, wall-clock vs CPU-core-s, `O(N × n)` vs `O(N)` scaling curves, unified per-model HPs (resolving `7.5e-7` vs `8e-6` vs `1e-6`), exact selected IDs, & public repro scripts | Complete reproducibility checklist + end-to-end runtime & energy breakdown |
| **`C13`** | `6hRP` | Structural repetition: two AF intros (`§2.1` & `§7`), omitted Code Gen domain intro, whimsical Zipf Appendix B, buried Appendix H | `Phase 4` | Consolidate Task Definitions (both AF & Code Generation) into `§2` before Method; cut duplicate §7 AF block; drop Appendix B Zipf pun; promote Future Work & Limitations into concise main Conclusion/Discussion within TMLR `12`-page recommendation | Single clean narrative flow matching TMLR Regular submission conventions |
| **`C14`** | `6hRP`, `Rh92` | Small fonts, low-resolution PNGs, overlapping text in figures | `Phase 4` | Regenerate all figures as vector PDFs / `≥ 300 DPI` plots (`matplotlib` shared theme, `≥ 10pt` labels, clean legends, exact axes) | Visual rendering review passes with `0` overlapping text or illegible legends |
| **`C15`** | `gHwi` | Broader Impact misses target-bias amplification, privacy/memorization/licensing/contamination, & E2E energy cost | `Phase 4` | Expand unnumbered `Broader Impact` section covering validation-bias amplification, memorization & benchmark contamination, licensing/provenance filters, deduplication safeguards, and selection + FT total energy accounting | Addresses every point raised in `gHwi`'s Broader Impact review |
| **`C16`** | Internal Check | Pre-existing bugs in repo evaluation & Lean 4 metric scripts | `Phase 0` | Keep hardened [zipfit.py](file:///Users/brandomiranda/ZIP-FIT/zip_fit/zipfit.py) unchanged; build clean tested eval harness in `experiments/09_tmlr_10742_major_revision_start_29Nov2026/scripts/` avoiding [ft_and_eval.py](file:///Users/brandomiranda/ZIP-FIT/experiments/rebuttals/zipfit/ft_and_eval.py#L13-L29) `[83:]` / [ft_and_eval.py](file:///Users/brandomiranda/ZIP-FIT/experiments/rebuttals/zipfit/ft_and_eval.py#L130) `read_problems()`, [lean4_utils.py](file:///Users/brandomiranda/ZIP-FIT/zip_fit/lean4_utils.py#L46-L83) dead recursive def/unbound `e`, and [lean4_comp_pass_at_k.py](file:///Users/brandomiranda/ZIP-FIT/zip_fit/metrics/lean4_comp_pass_at_k.py#L71) missing import + [line 173](file:///Users/brandomiranda/ZIP-FIT/zip_fit/metrics/lean4_comp_pass_at_k.py#L173) mean bug + [line 303](file:///Users/brandomiranda/ZIP-FIT/zip_fit/metrics/lean4_comp_pass_at_k.py#L303) `NameError` | New runner unit-tested locally on CPU before launching any GPU fine-tune |

---

## 3. Five-Phase Gated Execution Roadmap

### Phase 0 — Clean Runner, Split Manifests & CPU Compression-Mechanics Study (`~0.5–1 day`, `0` GPU-hours)
1. **Build deterministic split manifests (`C2`, `C16`):**
   - Partition HumanEval (`164` tasks) into deterministic disjoint `HumanEval-Val-82` (`task_ids[0:82]`) and `HumanEval-Test-82` (`task_ids[82:164]`) with SHA-256 verification. Add `MBPP` (`sanitized`, disjoint validation/test splits) and confirm `|Target ∩ Test| = 0` across all benchmarks.
   - Partition `ProofNet` (`n = 185` valid target, `n = 186` test) and `MiniF2F` (`n = 244` test), logging SHA-256 checksums.
2. **Run full lossless compression-mechanics suite (`C4`, `C5`, `C10`, `C11`):**
   - Compare on source pools:
     - Original asymmetric `1 - NCD(x, y)` with `LZ4-0` and `gzip-1..9`, `zstd-1..22`, `brotli`.
     - Reverse concatenation `y⊕x` and symmetrized `0.5 * (NCD(x,y) + NCD(y,x))`.
     - Raw containerless streams (`zlib.compressobj(wbits=-15)` and `lz4.block.compress(store_size=False)`) vs. framed headers; separators (`""`, `"\n"`, `"\x00"`).
     - Fixed-byte window truncation / sliding-chunked NCD (`128 B`, `256 B`, `512 B`, `1 KB`, `> 32 KB` overflow test).
     - **Asymmetric target-dictionary compression gain (`O(N)` scaling):** train a single target dictionary $D_p$ (`zstd.train_dictionary` / `zlib` `zdict`) on the target set and score per-byte savings $(C_{\text{raw}}(x) - C_{D_p}(x)) / |x|$.
   - Measure qualitative **Precision@100** (`Python AST parse rate` for code; `Lean 4 / keyword rate` for AF), sequence byte-length correlation `r(score, len)`, and redundancy (`MinHash 5-gram exact/near-dup fraction`, `Self-BLEU`).
3. **Gate 0 Decision Rule:** Select up to 3 well-characterized compression variants for GPU fine-tuning: (i) baseline paper `LZ4-0` / `gzip-1`, (ii) best length-normalized / `zstd` target-dictionary `O(N)` variant, and (iii) `ZIP-FIT + MinHash/MMR diversity deduplication`.

### Phase 1 — Diagnostic Baselines & Within-Domain Pools (`~1 day`, `2–4` A100 GPU-hours)
Run selection on **both Tier A (Noisy Mixed Pool)** and **Tier B (Hard Within-Domain Pool, zero C4/WikiText)** for Code and AF across all 12 methods (`C6`, `C7`, `C10`, `C12`):
- **CPU / Lexical controls:** `Random`, `Regex+Length` (`def \w+\(` / `theorem ` + length-band match), `BM25`, `Character 4-gram TF-IDF`, `Token TF-IDF`, `MinHash / Levenshtein`.
- **Target-aware & Baseline Resampling:** `DSIR`, `D4` (`opt-125m`, explicitly marked task-agnostic deduplication), `ZIP-FIT` (`Phase 0` finalists).
- **Neural Target-Aware:** Dense embedding cosine kNN (`BAAI/bge-small-en-v1.5`, `intfloat/e5-small-v2`), `Target-Set Cross-Entropy / Perplexity` (base model scoring), and `LESS` gradient selection.
- Log wall-clock runtime, CPU-core-seconds, GPU-hours, peak RAM/VRAM, pairwise compression count `N × n`, scaling curves over `n ∈ {10, 25, 50, 82, 185}`, and save exact selected sample IDs (`JSONL`).

### Phase 2 — Decontaminated Multi-Seed Code Generation Experiments (`~2–3 days`, `30–60` A100 GPU-hours)
1. **Models & Training Regimes (`C1`, `C2`, `C3`, `C6`, `C7`):**
   - `Gemma2-2B` (Full FT + 4-bit QLoRA) and `CodeGemma-2B` (Full FT) on **Tier A** and **Tier B** (`1M` selected tokens + **Full-Pool FT** reference, single unified HP table with response/code completion formatting verified cleanly).
   - `5` independent seeds on `Gemma2-2B` (`Full FT` & `QLoRA`) across top baselines + `ZIP-FIT` finalists; `3` seeds on `CodeGemma-2B`.
2. **Evaluations (Strictly Disjoint):**
   - **`HumanEval-Test-82` (`[82:164]`)** and **disjoint `MBPP` (`sanitized` test)** via greedy `Pass@1` + multi-sample (`n = 30`, `Pass@1` & `Pass@10`) with **bootstrap 95% CIs** and **paired two-sided McNemar exact tests** per problem.
3. **Controlled Length + Source Decile Intervention (`C8`):** Within `Python-only` Stack docstrings (same source, restricted `150–400 B` band), stratify candidates into alignment deciles and correlate with downstream `HumanEval-Test-82` CE and `Pass@1`.

### Phase 3 — Multi-Seed Autoformalization With Lean 4 Verification (`~2–3 days`, `30–60` A100 GPU-hours)
1. **Models & Data (`C1`, `C3`, `C6`, `C7`):**
   - `InternLM-Math-Plus-1.8B`, `Gemma2-2B`, and `Mistral-7B` (`3` seeds across Tier A and Tier B AF pools, plus Full-Pool FT).
2. **Functional Lean 4 Evaluation Metrics (`C1`):**
   - **Metric 1 (Syntactic Validity):** Strict Lean 4 + `Mathlib` type-checking / elaboration `Pass@1` and `Pass@5` (using fixed `PyPantograph` harness with clean theorem-extraction fallback diagnostics, reporting raw parse vs. strict elaboration vs. no-`sorry` compilation).
   - **Metric 2 (Semantic Equivalence):** Back-translation / bidirectional formal equivalence check (e.g., `BEq` / symbolic equivalence + verifier-checked LLM-as-Judge sample on `ProofNet` test `n = 186` and `MiniF2F` test `n = 244`).
   - Keep ProofNet test CE curves explicitly labeled as secondary optimization diagnostics, include `LeanDojo` cleanly on Mistral-7B in the Fig. 3 correlation table (`LOO R²` reported transparently alongside Pearson/Spearman/Cook's `D`), and add the within-domain decile intervention (`C8`).

### Phase 4 — Honest Calibration, Draft TMLR v2 Paper & Resubmission (`~2 days`)
Create **`paper_latex/TMLR_2026_ZipFit_v2/`** (preserving original [TMLR_2026_ZipFit](file:///Users/brandomiranda/ZIP-FIT/paper_latex/TMLR_2026_ZipFit/00_tmlr_zipfit.tex) unchanged), adhering strictly to one of **three pre-committed empirical outcome contingencies**:

| Phase 2–3 Outcome | Honest TMLR Positioning (Zero Overclaiming) | Expected AE / `gHwi` Verdict |
|---|---|---|
| **Case A (Strong Win):** Length-normalized / `zstd`-dict `ZIP-FIT` beats `Char TF-IDF`, `BM25`, & matches `bge-small` kNN on disjoint `n = 82` + `MBPP` + Lean 4 | Strongest submission: algorithmic length fix + downstream task wins at `10x–1000x` lower selection cost than embeddings/gradients | Clear **Accept** |
| **Case B (Efficiency Tie):** `ZIP-FIT` matches `bge-small`/`LESS` within CIs (`p > 0.05`) on disjoint sets, while beating `Random`, `D4`, & `DSIR` CE at CPU-only speeds | Frame cleanly as **Pareto compute efficiency**: matches neural retrieval quality with zero GPU/proxy model and clear failure modes (`>32 KB`, paraphrases) | Clear **Accept** (fits TMLR bar) |
| **Case C (Lexical Pre-Filter):** `Char 4-gram TF-IDF` / `BM25` matches or ties `ZIP-FIT`, showing compression similarity acts as a fast surface syntactic filter | Frame as a rigorous **mechanistic characterization** answering `gHwi`'s exact invitation: *"valuable even if compression similarity ultimately behaves mainly as a strong lexical or local-pattern baseline"* | **Accept** if claims are framed accurately around mechanics |

Run double-blind anonymity checks, `≥ 300 DPI` / vector figure visual inspection (`C14`), Broader Impact rewrite (`C15`), and 2-stage Mid QA before OpenReview Major Revision upload linking `R6xyADAmh5`.

---

## 4. Open Questions & Decisions Required From Brando Before Running GPU Phases

1. **Compute Cluster Access:** Confirm target cluster (Stanford Scamp / Sherlock / Stanford HAI GPU quota) and available HuggingFace cache/paths before coding `Phase 0–1` launchers.
2. **Lean 4 / Mathlib Pin:** Confirm exact `Lean 4` + `Mathlib4` commit used in [ProofNet](file:///Users/brandomiranda/ZIP-FIT/data/split_data/proofnet/test.jsonl) and [MiniF2F](file:///Users/brandomiranda/ZIP-FIT/data/split_data/minif2f/test.jsonl) (`header` imports) so Phase 3 compilation `Pass@k` has zero environment-mismatch false negatives.
3. **Co-Author Scope Sign-Off:** Confirm whether Elyas Obbad / Rylan Schaeffer will review `TMLR_2026_ZipFit_v2` framing (especially the honest disclosure of the `#10742` HumanEval overlap fix and Case A/B/C scope calibration).
