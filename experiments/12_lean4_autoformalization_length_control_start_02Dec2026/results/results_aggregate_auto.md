# Exp 12 results: Lean 4 autoformalization (ProofNet#-test, n=186)

**As of:** 12-03-2026 02:48 PST  
**Runs:** 21  
**Lean controls:** {'positive_control_compiled': 180, 'positive_total': 186, 'negative_control_compiled': 1, 'negative_total': 5, 'unique_candidates': 34107, 'wall_s': 9110.434650421143}  
**Judge controls:** {'judge_model': '/lfs/skampere3/0/brando9/hf_cache/hub/models--Qwen--Qwen3.6-27B/snapshots/6a9e13bd6fc8f0983b9b99948120bc37f49c13e9', 'gold_faithful_rate': 0.989247311827957, 'mismatch_faithful_rate': 0.0, 'unparsed': 59, 'n_items': 4656}  
**Compiled candidates missing a judge verdict:** 0

## Preregistered decision (PREREG §5): H_AF = **NOT SUPPORTED**

- faithful@1: `zipfit_gzip_l6` − `length_matched_random` = +0.59 pp, 95% CI [-0.25, +1.65] → NO SIGNIFICANT DIFFERENCE
- faithful@1: `zipfit_gzip_l6` − `bm25` = +1.74 pp, 95% CI [+0.54, +3.21] → PRIMARY BETTER
- faithful@1: `zipfit_gzip_l6` − `random` = +1.11 pp, 95% CI [+0.04, +2.44] → PRIMARY BETTER
- faithful@1: `zipfit_gzip_l6` − `gzip_level0_control` = +0.25 pp, 95% CI [-0.34, +0.97] → NO SIGNIFICANT DIFFERENCE
- compile@1: `zipfit_gzip_l6` − `length_matched_random` = +1.67 pp, 95% CI [-0.04, +3.32] → NO SIGNIFICANT DIFFERENCE
- compile@1: `zipfit_gzip_l6` − `bm25` = +8.55 pp, 95% CI [+5.73, +11.54] → PRIMARY BETTER
- compile@1: `zipfit_gzip_l6` − `random` = +4.89 pp, 95% CI [+2.69, +7.17] → PRIMARY BETTER
- compile@1: `zipfit_gzip_l6` − `gzip_level0_control` = +0.97 pp, 95% CI [-0.77, +2.63] → NO SIGNIFICANT DIFFERENCE

## Per-method (mean ± SD over seeds, percent)

| Method | seeds | faithful@1 | compile@1 | faithful@10 | compile@10 | greedy compile | greedy faithful | shape-ok | median stmt chars | CE gold (nats/tok) | docs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `dsir` | 3 | 3.12 ± 0.35 | 18.46 ± 0.47 | 9.86 ± 2.17 | 48.21 ± 2.24 | 26.70 ± 1.35 | 6.09 ± 1.35 | 100.00 ± 0.00 | 136 | 1.3762 | 16345 |
| `zipfit_gzip_l6` | 3 | 2.89 ± 0.11 | 16.67 ± 1.46 | 8.06 ± 0.93 | 42.83 ± 0.82 | 24.55 ± 2.96 | 3.94 ± 0.62 | 99.86 ± 0.06 | 124 | 1.3960 | 18498 |
| `gzip_level0_control` | 3 | 2.63 ± 0.30 | 15.70 ± 0.96 | 6.99 ± 1.42 | 43.01 ± 2.15 | 23.12 ± 2.79 | 4.66 ± 0.31 | 99.66 ± 0.40 | 115 | 1.4332 | 20978 |
| `length_matched_random` | 3 | 2.29 ± 0.03 | 15.00 ± 0.27 | 7.35 ± 0.62 | 41.58 ± 1.55 | 21.15 ± 1.12 | 4.30 ± 0.93 | 99.98 ± 0.03 | 126 | 1.4411 | 18497 |
| `random` | 3 | 1.77 ± 0.14 | 11.77 ± 1.13 | 6.27 ± 1.35 | 35.66 ± 3.06 | 16.49 ± 1.73 | 1.97 ± 0.62 | 99.95 ± 0.09 | 146 | 1.4102 | 10873 |
| `bm25` | 3 | 1.15 ± 0.49 | 8.12 ± 3.47 | 4.48 ± 2.17 | 30.11 ± 9.81 | 10.57 ± 5.22 | 1.25 ± 0.82 | 99.98 ± 0.03 | 142 | 1.3792 | 12091 |
| `base` | 3 | 0.00 ± 0.00 | 0.05 ± 0.00 | 0.00 ± 0.00 | 0.54 ± 0.00 | 0.54 ± 0.00 | 0.00 ± 0.00 | 11.43 ± 0.30 | 331 | 1.4721 | None |

## Paired bootstrap over 186 problems (seed-averaged per problem, 10k resamples), method − reference, pp

| Method | vs | Metric | Δ | 95% CI | p | Holm (faithful@1 vs primary) |
|---|---|---|---|---|---|---|
| `base` | `zipfit_gzip_l6` | faithful@1 | -2.89 | [-4.93, -1.24] | 0.0000 | 0.0000 |
| `base` | `zipfit_gzip_l6` | compile@1 | -16.61 | [-20.52, -13.05] | 0.0000 |  |
| `base` | `zipfit_gzip_l6` | faithful@10 | -8.06 | [-11.83, -4.66] | 0.0000 |  |
| `base` | `zipfit_gzip_l6` | compile@10 | -42.29 | [-48.92, -35.84] | 0.0000 |  |
| `bm25` | `zipfit_gzip_l6` | faithful@1 | -1.74 | [-3.21, -0.54] | 0.0004 | 0.0020 |
| `bm25` | `zipfit_gzip_l6` | compile@1 | -8.55 | [-11.54, -5.73] | 0.0000 |  |
| `bm25` | `zipfit_gzip_l6` | faithful@10 | -3.58 | [-6.99, -0.36] | 0.0278 |  |
| `bm25` | `zipfit_gzip_l6` | compile@10 | -12.72 | [-18.46, -6.99] | 0.0000 |  |
| `dsir` | `zipfit_gzip_l6` | faithful@1 | +0.23 | [-0.14, +0.59] | 0.2204 | 0.6036 |
| `dsir` | `zipfit_gzip_l6` | compile@1 | +1.79 | [-0.02, +3.66] | 0.0510 |  |
| `dsir` | `zipfit_gzip_l6` | faithful@10 | +1.79 | [-0.36, +4.12] | 0.1084 |  |
| `dsir` | `zipfit_gzip_l6` | compile@10 | +5.38 | [+0.90, +10.04] | 0.0188 |  |
| `gzip_level0_control` | `zipfit_gzip_l6` | faithful@1 | -0.25 | [-0.97, +0.34] | 0.4426 | 0.6036 |
| `gzip_level0_control` | `zipfit_gzip_l6` | compile@1 | -0.97 | [-2.63, +0.77] | 0.2658 |  |
| `gzip_level0_control` | `zipfit_gzip_l6` | faithful@10 | -1.08 | [-3.41, +1.25] | 0.3850 |  |
| `gzip_level0_control` | `zipfit_gzip_l6` | compile@10 | +0.18 | [-3.58, +3.94] | 0.9434 |  |
| `length_matched_random` | `zipfit_gzip_l6` | faithful@1 | -0.59 | [-1.65, +0.25] | 0.2012 | 0.6036 |
| `length_matched_random` | `zipfit_gzip_l6` | compile@1 | -1.67 | [-3.32, +0.04] | 0.0552 |  |
| `length_matched_random` | `zipfit_gzip_l6` | faithful@10 | -0.72 | [-2.69, +1.25] | 0.5096 |  |
| `length_matched_random` | `zipfit_gzip_l6` | compile@10 | -1.25 | [-5.38, +2.87] | 0.5474 |  |
| `random` | `zipfit_gzip_l6` | faithful@1 | -1.11 | [-2.44, -0.04] | 0.0420 | 0.1680 |
| `random` | `zipfit_gzip_l6` | compile@1 | -4.89 | [-7.17, -2.69] | 0.0000 |  |
| `random` | `zipfit_gzip_l6` | faithful@10 | -1.79 | [-4.66, +0.90] | 0.2084 |  |
| `random` | `zipfit_gzip_l6` | compile@10 | -7.17 | [-11.83, -2.51] | 0.0020 |  |
| `base` | `random` | faithful@1 | -1.77 | [-3.19, -0.70] | 0.0000 |  |
| `base` | `random` | compile@1 | -11.72 | [-14.93, -8.80] | 0.0000 |  |
| `base` | `random` | faithful@10 | -6.27 | [-9.68, -3.41] | 0.0000 |  |
| `base` | `random` | compile@10 | -35.13 | [-41.04, -29.39] | 0.0000 |  |
| `bm25` | `random` | faithful@1 | -0.63 | [-1.31, -0.02] | 0.0388 |  |
| `bm25` | `random` | compile@1 | -3.66 | [-5.56, -1.97] | 0.0000 |  |
| `bm25` | `random` | faithful@10 | -1.79 | [-4.84, +1.08] | 0.2050 |  |
| `bm25` | `random` | compile@10 | -5.56 | [-10.04, -1.08] | 0.0116 |  |
| `dsir` | `random` | faithful@1 | +1.34 | [+0.23, +2.69] | 0.0140 |  |
| `dsir` | `random` | compile@1 | +6.68 | [+4.44, +9.09] | 0.0000 |  |
| `dsir` | `random` | faithful@10 | +3.58 | [+0.36, +6.99] | 0.0374 |  |
| `dsir` | `random` | compile@10 | +12.54 | [+8.06, +17.20] | 0.0000 |  |
| `gzip_level0_control` | `random` | faithful@1 | +0.86 | [-0.13, +2.04] | 0.0928 |  |
| `gzip_level0_control` | `random` | compile@1 | +3.92 | [+1.92, +5.99] | 0.0002 |  |
| `gzip_level0_control` | `random` | faithful@10 | +0.72 | [-1.61, +3.05] | 0.4952 |  |
| `gzip_level0_control` | `random` | compile@10 | +7.35 | [+2.87, +11.83] | 0.0008 |  |
| `length_matched_random` | `random` | faithful@1 | +0.52 | [-0.00, +1.13] | 0.0536 |  |
| `length_matched_random` | `random` | compile@1 | +3.23 | [+1.74, +4.86] | 0.0000 |  |
| `length_matched_random` | `random` | faithful@10 | +1.08 | [-1.25, +3.41] | 0.3762 |  |
| `length_matched_random` | `random` | compile@10 | +5.91 | [+2.15, +9.86] | 0.0016 |  |
| `zipfit_gzip_l6` | `random` | faithful@1 | +1.11 | [+0.04, +2.44] | 0.0420 |  |
| `zipfit_gzip_l6` | `random` | compile@1 | +4.89 | [+2.69, +7.17] | 0.0000 |  |
| `zipfit_gzip_l6` | `random` | faithful@10 | +1.79 | [-0.90, +4.66] | 0.2084 |  |
| `zipfit_gzip_l6` | `random` | compile@10 | +7.17 | [+2.51, +11.83] | 0.0020 |  |
