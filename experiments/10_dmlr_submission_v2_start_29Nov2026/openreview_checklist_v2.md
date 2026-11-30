# OpenReview Form Answers — `ZIP-FIT` DMLR v2 (`10_dmlr_submission_v2_start_29Nov2026`)

**Doc link:** <https://github.com/stair-lab/ZIP-FIT/blob/main/experiments/10_dmlr_submission_v2_start_29Nov2026/openreview_checklist_v2.md>
**As of:** 11-29-2026 (`DMLR_2026_ZipFit_v2`)
**Target Venue:** Journal of Data-centric Machine Learning Research (DMLR) — <https://openreview.net/group?id=DMLR>

**TLDR:** Complete OpenReview DMLR form answers for **ZIP-FIT: Embedding-Free Data Selection via Compression-Based Alignment** (`00_dmlr_zipfit_v2.pdf`, `26` pp., `0` errors / `0` undefined references), including exact `01_abstract.tex` copy, all 7 Stanford authors, Data-centric scope statement, full prior-publication + concluded Transactions on Machine Learning Research (TMLR) `#10742` / International Conference on Learning Representations (ICLR) rejection disclosures, and the 5 human-only gates (`⚠`: login if needed, Funding, Competing interests / 3-year conflicts, 7-author consent, and final Submit click).

---

## Pre-Flight Files to Upload
- **PDF:** [00_dmlr_zipfit_v2.pdf](file:///Users/brandomiranda/ZIP-FIT/paper_latex/DMLR_2026_ZipFit_v2/00_dmlr_zipfit_v2.pdf) (`26` pages, single-blind with all 7 Stanford authors on page 1)
- **Clean Source Archive (if requested):** `paper_latex/DMLR_2026_ZipFit_v2_source.tar.gz` (`9.2` MiB / `9.6` MB)

---

## Title
```text
ZIP-FIT: Embedding-Free Data Selection via Compression-Based Alignment
```

## Abstract (Verbatim from `paper_latex/DMLR_2026_ZipFit_v2/01_abstract.tex`)
```text
Task-aware data selection is crucial for adapting language models (LMs) to specialized domains, yet existing approaches either ignore the target distribution, require costly graphics processing unit (GPU) embedding or gradient computation, or rely on noisy hashed n-gram features. We present ZIP-FIT, an embedding-free data selection framework that ranks candidate training examples against a small target set using Normalized Compression Distance (NCD) instantiated with standard lossless compressors (defaulting to lightweight Lempel–Ziv 4 [LZ4] or gzip). We pair an empirical fine-tuning evaluation on Autoformalization (AF) and Python code generation with a rigorous mechanistic characterization of when and why lossless compression selection succeeds or fails. In mixed source pools containing web text (Colossal Clean Crawled Corpus [C4], WikiText), ZIP-FIT accelerates cross-entropy (CE) convergence over Data Selection via Importance Resampling (DSIR) and task-agnostic Document De-Duplication and Diversification (D4) across five model-task pairs (reaching DSIR's minimum test CE with 13.79%–85.11% fewer training tokens) while running on a single central processing unit (CPU) node (32s–85s vs. 97s DSIR and 5h–19h D4 and Low-rank gradiEnt Similarity Search [LESS]). Promoting HumanEval Pass@k into the main paper with an explicit verification of its evaluation script, we show that while ZIP-FIT matches or edges full fine-tuning (FT) LESS (18.86% vs. 18.06%) and improves 4-bit Quantized Low-Rank Adaptation (QLoRA) Pass@1 (12.19% vs. 9.14% DSIR and 6.09% base), Full FT margins are within single-seed sampling noise, DSIR leads Pass@10 (44.27% vs. 41.78%), and the legacy evaluation script scored all n=164 tasks (50% target-to-test overlap). Finally, we prove a general length-ratio ceiling governing pairwise NCD, isolate framing header overhead as the driver of cross-length degradation (dropping mixed-length area under the receiver operating characteristic curve [AUROC] from 1.0000 to 0.5694 under framed gzip-1/LZ4-0), and show that headerless LZ4.block (0.9982 AUROC) or an asymmetric O(N) raw DEFLATE target-dictionary (zdict) per-byte gain (1.0000 AUROC, 68.9x faster than gzip-1 at n=185 targets) eliminates both length-ratio collapse and O(N x n) scaling.
```

## Authors (Single-Blind, OpenReview Profile Required Per Author `⚠`)
1. Elyas Obbad (Stanford University, Computer Science)
2. Brando Miranda (`brando9@stanford.edu`, Stanford University, Computer Science)
3. Iddah Mlauzi (Stanford University, Computer Science)
4. Rylan Schaeffer (Stanford University, Computer Science)
5. Kamal Obbad (Stanford University, Biophysics Program, School of Medicine)
6. Suhana Bedi (Stanford University, Biomedical Data Science, School of Medicine)
7. Sanmi Koyejo (Stanford University, Computer Science)

`⚠` **Human-only gate:** Confirm all 7 OpenReview profiles exist and co-author consent is obtained before clicking Submit.

## Keywords
```text
data selection, data quality, lossless compression, normalized compression distance, target-dictionary compression, task-aware fine-tuning, autoformalization, code generation, large language models
```

## Data-Centric Scope Statement (DMLR Requirement)
```text
ZIP-FIT is a data-selection framework that selects fine-tuning examples by measuring compression-based alignment between candidate data and a small target validation set, using CPU-only lossless compression. Beyond empirical fine-tuning comparisons across Autoformalization and code generation, this v2 manuscript contributes a quantitative mechanistic analysis of compression-based selection—isolating framing headers, sequence-length ratio bounds, lexical term frequency-inverse document frequency (TF-IDF) controls, leave-one-out (LOO) leverage diagnostics, and O(N) target-dictionary scoring.
```

## Prior-Publication, Extended-Submission & Prior-Review Disclosure (Transparent)
```text
Preprint & Non-Archival Workshop History:
- arXiv preprint (non-archival): https://arxiv.org/abs/2410.18194.
- Extended-submission rule (>=30% new content over workshop poster): Yes, this manuscript extends "ZIP-FIT: Embedding-Free Data Selection via Compression-Based Alignment for Code" (poster at the International Conference on Machine Learning [ICML] 2025 DataWorld workshop, https://icml.cc/virtual/2025/48702), which covered only the code-generation subset. The DMLR v2 submission adds: Autoformalization experiments (§4–§5), observational correlation + leave-one-out leverage diagnostics (§3), misalignment filtering (§5), HumanEval Full FT/LESS/QLoRA comparisons in main text (§4.2), a systematic 17-method CPU lossless-mechanics, framing-header, length-ceiling, and O(N) target-dictionary (zdict) study (§6), and expanded Broader Impact analysis.

Concluded Archival Submissions (Zero Concurrent Submissions Under Review):
- ICLR 2025 full submission (https://openreview.net/forum?id=4JBEpP6eRS): Rejected (8/6/3/1).
- ICLR 2026 code-focused submission (https://openreview.net/forum?id=WgZ9C4q9nH): Concluded (2/4/6/6/4).
- TMLR Submission #10742 (https://openreview.net/forum?id=R6xyADAmh5): Rejected with Major Revision option on 10-10-2026 (modified 10-13-2026; reviews 6hRP, gHwi, Rh92; Action Editor [AE] Yen-Chang Hsu). Since #10742, DMLR v2 corrects the lossless-compression interpretation (§6.1), removes unsupported causality wording (§3), derives and proves the Length-Ratio Ceiling Proposition + container headers + O(N) target-dictionary compression + lexical TF-IDF controls (§2.3, §6.2), promotes HumanEval Pass@k to the main paper while explicitly disclosing the legacy script's n=164 split overlap and single-seed uncertainty (§4.2), adds LOO Cook's D leverage checks (§3), consolidates task sections (§2), expands Broader Impact, and states remaining open GPU-scale items (multi-seed disjoint n=82 HumanEval and Mostly Basic Python Problems [MBPP], plus Lean 4 compilation/equivalence) explicitly in Limitations (§7.1).
```

## Compliance & Availability Fields
- **Institutional Review Board (IRB) / Human Subjects:** `N/A — no human subjects research; all datasets and evaluation benchmarks are pre-existing public corpora.`
- **New Dataset / Benchmark Datasheet:** `N/A — introduces no new dataset or benchmark.`
- **Code Availability:** `https://github.com/stair-lab/ZIP-FIT (Apache 2.0; pip install zip-fit)`
- **Funding `⚠`:** Human-only field (`TBD by Brando — e.g., Stanford Trustworthy AI Research grants / fellowships`).
- **Competing Interests `⚠`:** Human-only field (`TBD by Brando — confirm none or list affiliations`).
- **Conflicts of Interest `⚠`:** Domain conflict `stanford.edu` (all authors); verify 3-year per-author external affiliations/collaborators and DMLR Action Editor list before submitting.
