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
