# Results — ZIP-FIT Phase 1 (disjoint HumanEval-B, n=82)

**As of:** 12-01-2026 03:43 PST  
**Model:** `/scratch/users/brando9/zipfit_p1/models/Qwen2.5-1.5B`  
**Harness:** custom PyTorch/HF LoRA trainer + HF generate + subprocess HumanEval executor (train_and_eval.py)  
**Runs found:** 33 (methods x seeds)

## Per-method (mean ± sd over seeds)

| Method | seeds | Pass@1 (n=20, unbiased) | Pass@10 | Greedy Pass@1 | CE on B solutions | docs | trained tokens |
|---|---|---|---|---|---|---|---|
| `gzip_level0_control` | 3 | 37.66 ± 0.26 | 66.18 ± 0.79 | 43.09 | 0.4769 | 16823 | 1998848 |
| `length_matched_random` | 3 | 36.24 ± 1.44 | 64.42 ± 2.31 | 44.31 | 0.4766 | 16502 | 1998848 |
| `zipfit_gzip_l6` | 3 | 35.24 ± 0.60 | 64.21 ± 2.59 | 40.65 | 0.4754 | 16610 | 1998848 |
| `zipfit_lz4_l0` | 3 | 33.35 ± 0.52 | 63.89 ± 2.09 | 39.02 | 0.4767 | 16431 | 1998848 |
| `zipfit_sym_gzip_l6` | 3 | 31.97 ± 1.19 | 63.50 ± 2.69 | 36.99 | 0.4862 | 8146 | 1998848 |
| `embedding_knn` | 3 | 31.44 ± 1.10 | 61.00 ± 1.80 | 38.62 | 0.4849 | 11938 | 1998848 |
| `base` | 3 | 31.40 ± 1.04 | 61.46 ± 2.18 | 37.80 | 0.5163 | None | None |
| `random` | 3 | 31.20 ± 0.86 | 61.28 ± 1.19 | 38.21 | 0.4888 | 3828 | 1998848 |
| `char_ngram_tfidf` | 3 | 30.75 ± 0.48 | 60.89 ± 1.34 | 35.77 | 0.4878 | 6399 | 1998848 |
| `dsir` | 3 | 30.30 ± 0.86 | 62.26 ± 1.85 | 37.80 | 0.4839 | 14328 | 1998848 |
| `bm25` | 3 | 29.86 ± 0.96 | 61.11 ± 1.27 | 36.59 | 0.4974 | 2749 | 1998848 |

## Paired bootstrap (problem-level, seeds averaged per problem, 10k resamples), Δ in pp

| Method | vs | Metric | Δ | 95% CI | p (boot) | Holm p (vs primary, Pass@1) |
|---|---|---|---|---|---|---|
| `base` | `zipfit_gzip_l6` | pass@1 | -3.84 | [-5.71, -1.99] | 0.0000 | 0.0000 |
| `base` | `zipfit_gzip_l6` | pass@10 | -2.76 | [-6.32, +0.78] | 0.1286 |  |
| `bm25` | `zipfit_gzip_l6` | pass@1 | -5.39 | [-7.24, -3.66] | 0.0000 | 0.0000 |
| `bm25` | `zipfit_gzip_l6` | pass@10 | -3.10 | [-6.45, +0.14] | 0.0600 |  |
| `char_ngram_tfidf` | `zipfit_gzip_l6` | pass@1 | -4.49 | [-6.22, -2.87] | 0.0000 | 0.0000 |
| `char_ngram_tfidf` | `zipfit_gzip_l6` | pass@10 | -3.32 | [-6.46, -0.48] | 0.0214 |  |
| `dsir` | `zipfit_gzip_l6` | pass@1 | -4.94 | [-6.65, -3.27] | 0.0000 | 0.0000 |
| `dsir` | `zipfit_gzip_l6` | pass@10 | -1.95 | [-5.37, +1.22] | 0.2368 |  |
| `embedding_knn` | `zipfit_gzip_l6` | pass@1 | -3.80 | [-5.61, -2.09] | 0.0000 | 0.0000 |
| `embedding_knn` | `zipfit_gzip_l6` | pass@10 | -3.22 | [-6.88, +0.14] | 0.0638 |  |
| `gzip_level0_control` | `zipfit_gzip_l6` | pass@1 | +2.42 | [+0.96, +3.86] | 0.0008 | 0.0024 |
| `gzip_level0_control` | `zipfit_gzip_l6` | pass@10 | +1.96 | [+0.05, +4.00] | 0.0442 |  |
| `length_matched_random` | `zipfit_gzip_l6` | pass@1 | +1.00 | [-0.43, +2.44] | 0.1768 | 0.1768 |
| `length_matched_random` | `zipfit_gzip_l6` | pass@10 | +0.21 | [-1.79, +2.06] | 0.8220 |  |
| `random` | `zipfit_gzip_l6` | pass@1 | -4.04 | [-5.75, -2.46] | 0.0000 | 0.0000 |
| `random` | `zipfit_gzip_l6` | pass@10 | -2.94 | [-5.94, -0.18] | 0.0360 |  |
| `zipfit_lz4_l0` | `zipfit_gzip_l6` | pass@1 | -1.89 | [-3.29, -0.63] | 0.0026 | 0.0052 |
| `zipfit_lz4_l0` | `zipfit_gzip_l6` | pass@10 | -0.32 | [-2.77, +2.06] | 0.7892 |  |
| `zipfit_sym_gzip_l6` | `zipfit_gzip_l6` | pass@1 | -3.27 | [-4.78, -1.83] | 0.0000 | 0.0000 |
| `zipfit_sym_gzip_l6` | `zipfit_gzip_l6` | pass@10 | -0.71 | [-4.16, +2.89] | 0.6830 |  |
| `base` | `random` | pass@1 | +0.20 | [-1.22, +1.85] | 0.8284 |  |
| `base` | `random` | pass@10 | +0.18 | [-2.99, +3.32] | 0.9004 |  |
| `bm25` | `random` | pass@1 | -1.34 | [-2.56, -0.14] | 0.0286 |  |
| `bm25` | `random` | pass@10 | -0.17 | [-3.09, +2.81] | 0.8914 |  |
| `char_ngram_tfidf` | `random` | pass@1 | -0.45 | [-1.63, +0.73] | 0.4488 |  |
| `char_ngram_tfidf` | `random` | pass@10 | -0.39 | [-3.10, +2.27] | 0.7648 |  |
| `dsir` | `random` | pass@1 | -0.89 | [-2.26, +0.49] | 0.1974 |  |
| `dsir` | `random` | pass@10 | +0.98 | [-2.09, +4.27] | 0.5500 |  |
| `embedding_knn` | `random` | pass@1 | +0.24 | [-1.00, +1.54] | 0.7164 |  |
| `embedding_knn` | `random` | pass@10 | -0.28 | [-2.85, +2.23] | 0.8246 |  |
| `gzip_level0_control` | `random` | pass@1 | +6.46 | [+4.25, +8.66] | 0.0000 |  |
| `gzip_level0_control` | `random` | pass@10 | +4.90 | [+1.99, +8.18] | 0.0004 |  |
| `length_matched_random` | `random` | pass@1 | +5.04 | [+2.97, +7.13] | 0.0000 |  |
| `length_matched_random` | `random` | pass@10 | +3.15 | [+0.42, +6.10] | 0.0210 |  |
| `zipfit_gzip_l6` | `random` | pass@1 | +4.04 | [+2.46, +5.75] | 0.0000 |  |
| `zipfit_gzip_l6` | `random` | pass@10 | +2.94 | [+0.18, +5.94] | 0.0360 |  |
| `zipfit_lz4_l0` | `random` | pass@1 | +2.15 | [+0.61, +3.72] | 0.0050 |  |
| `zipfit_lz4_l0` | `random` | pass@10 | +2.62 | [+0.22, +5.29] | 0.0292 |  |
| `zipfit_sym_gzip_l6` | `random` | pass@1 | +0.77 | [-0.45, +1.97] | 0.2168 |  |
| `zipfit_sym_gzip_l6` | `random` | pass@10 | +2.23 | [-0.74, +5.55] | 0.1516 |  |

## Preregistered decision (PREREG.md §4)

- `zipfit_gzip_l6` vs `length_matched_random`: Δ(primary−control) = -1.00 pp, CI [-2.44, +0.43] → **NO SIGNIFICANT DIFFERENCE**
- `zipfit_gzip_l6` vs `bm25`: Δ(primary−control) = +5.39 pp, CI [+3.66, +7.24] → **PRIMARY BETTER (CI excludes 0)**
- `zipfit_gzip_l6` vs `random`: Δ(primary−control) = +4.04 pp, CI [+2.46, +5.75] → **PRIMARY BETTER (CI excludes 0)**

H* is SUPPORTED only if the primary beats BOTH `length_matched_random` and `bm25` with CIs excluding 0; otherwise NOT SUPPORTED (pivot per PREREG §5).

