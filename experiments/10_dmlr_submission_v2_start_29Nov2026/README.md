# Experiment 10: `ZIP-FIT` DMLR v2 Submission & CPU Compression-Mechanics Study

**Doc link:** <https://github.com/stair-lab/ZIP-FIT/tree/main/experiments/10_dmlr_submission_v2_start_29Nov2026>
**As of:** 11-29-2026 (`main`)
**Status:** `ACTIVE — V2 MANUSCRIPT COMPILED & MECHANICS VERIFIED; BROWSER STAGING READY`

**TLDR:** Created the upgraded Journal of Data-centric Machine Learning Research (DMLR) v2 submission package ([00_dmlr_zipfit_v2.pdf](file:///Users/brandomiranda/ZIP-FIT/paper_latex/DMLR_2026_ZipFit_v2/00_dmlr_zipfit_v2.pdf), `26` pp., `0` errors / `0` undefined references) backed by a new deterministic single-thread central processing unit (CPU) mechanics, framing-header, length-ratio ceiling, and $O(N)$ `zlib zdict` study ([run_cpu_mechanics_study.py](file:///Users/brandomiranda/ZIP-FIT/experiments/10_dmlr_submission_v2_start_29Nov2026/run_cpu_mechanics_study.py)). Original submission folders ([DMLR_2026_ZipFit](file:///Users/brandomiranda/ZIP-FIT/paper_latex/DMLR_2026_ZipFit/00_dmlr_zipfit.tex), [TMLR_2026_ZipFit](file:///Users/brandomiranda/ZIP-FIT/paper_latex/TMLR_2026_ZipFit/00_tmlr_zipfit.tex), [01_dmlr_submission](file:///Users/brandomiranda/ZIP-FIT/experiments/01_dmlr_submission/README.md), [03_tmlr_submission](file:///Users/brandomiranda/ZIP-FIT/experiments/03_tmlr_submission/README.md)) remain completely unchanged.

---

## Contents

| Artifact | Description |
|---|---|
| [run_cpu_mechanics_study.py](file:///Users/brandomiranda/ZIP-FIT/experiments/10_dmlr_submission_v2_start_29Nov2026/run_cpu_mechanics_study.py) | Deterministic 17-method CPU benchmark + `fig_ce_vs_gzip_align` leave-one-out (`LOO`) & HumanEval statistical re-analysis |
| [cpu_mechanics_results.json](file:///Users/brandomiranda/ZIP-FIT/experiments/10_dmlr_submission_v2_start_29Nov2026/results/cpu_mechanics_results.json) | Exact area under the receiver operating characteristic curve (`AUROC`), runtime, container header overhead, length-tier sweep, & `n`-scaling telemetry |
| [reanalysis_stats.json](file:///Users/brandomiranda/ZIP-FIT/experiments/10_dmlr_submission_v2_start_29Nov2026/results/reanalysis_stats.json) | Pixel-centroid ordinary least squares (`OLS`), Spearman, Kendall, Cook's `D`, & `LOO` regressions + HumanEval standard error (`SE`)/`z` table |
| [fig_length_window_ablation.pdf](file:///Users/brandomiranda/ZIP-FIT/experiments/10_dmlr_submission_v2_start_29Nov2026/plots/fig_length_window_ablation.pdf) | Vector length-sweep (`141 B`–`42.9 KB`) & `32 KB` window boundary plot |
| [fig_zdict_scaling.pdf](file:///Users/brandomiranda/ZIP-FIT/experiments/10_dmlr_submission_v2_start_29Nov2026/plots/fig_zdict_scaling.pdf) | Vector single-core scaling plot ($O(N \times n)$ Normalized Compression Distance [`NCD`] vs. $O(N)$ `zlib zdict`) |
| [00_dmlr_zipfit_v2.pdf](file:///Users/brandomiranda/ZIP-FIT/paper_latex/DMLR_2026_ZipFit_v2/00_dmlr_zipfit_v2.pdf) | Compiled 26-page DMLR v2 PDF (also archived in `paper_latex/DMLR_2026_ZipFit_v2_source.tar.gz`) |
| [openreview_checklist_v2.md](file:///Users/brandomiranda/ZIP-FIT/experiments/10_dmlr_submission_v2_start_29Nov2026/openreview_checklist_v2.md) | Complete pre-drafted OpenReview DMLR form fields & human-only (`⚠`) checklist |

---

## Deterministic Reproduction

```bash
python3 experiments/10_dmlr_submission_v2_start_29Nov2026/run_cpu_mechanics_study.py
(cd paper_latex/DMLR_2026_ZipFit_v2 && latexmk -pdf -interaction=nonstopmode 00_dmlr_zipfit_v2.tex)
python3 -m pytest -v
cmp -s CLAUDE.md AGENTS.md
```

---

## 2-Stage Mid QA Summary (`QA_BASE=a22572ad4691c655b90240b9c778d72b34f9786e`)

- **Stage 1 (`agy --model gemini-4-carbon-high`):** `PASS_WITH_FIXES` — synced Table 3 mixed-pool runtimes & Table 1 5-corpus ordinary least squares (`OLS`) precision to JSON telemetry, wrote full formal Proposition 1 `\begin{proof}` with exact container-header identity $c_{\mathrm{hdr}}$ and boundary slack $\delta$, fixed Figure 4 y-axis caption range, deduplicated `.bbl` entries, expanded first-use acronyms, and matched `01_abstract.tex` verbatim to `openreview_checklist_v2.md`.
- **Stage 2 (`agy --model gemini-pro-orchestrator`):** `PASS_WITH_FIXES` — fixed Figure 8 off-domain prose x-coordinates (`prose_median_bytes`), moved Figure 9 legend to avoid curve overlap, persisted `fig3_gpt2_loo_proofnet_val` / `fig3_mistral7b_loo_proofnet_val` into `reanalysis_stats.json`, tightened `lz4.frame` framing (`23 B` non-empty) + verified `0` monotonicity violations across all `79,920` Table 3 pairs, removed ungrounded Table 2 GPU counts, cleared `hyperref`/overfull warnings, and rebuilt `00_dmlr_zipfit_v2.pdf` (`26` pp.) + `DMLR_2026_ZipFit_v2_source.tar.gz`.
