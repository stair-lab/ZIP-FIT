# Experiment 15 Results: Length-Deconfounded Compression vs. Target-Dictionary Zstd & Dense Embedding-kNN

- **Date completed**: 2026-12-21 (10:29 PST / 12:29 CST)
- **Frozen Setup (SHA-256 byte-for-byte parity with Exp 13, `pre_audit15.json`)**: `Qwen/Qwen2.5-7B` (LoRA r=64, lr=2e-4, 2M token budget, 3 seeds `[42, 43, 44]`, `n = 16` samples at `T = 0.8` + greedy), 114,656-doc Lean 4 pool (`0 / 114,656` exact NL or 13-gram overlap with the 186 ProofNet#-test problems), Lean 4 v4.18 + Mathlib with `set_option autoImplicit false`, `Qwen3.6-27B` semantic faithfulness judge.
- **Controls & Independent QA Parity**:
  - Lean positive controls: **177 / 186 (95.2%)** compiled; Lean negative controls: **0 / 5** compiled; `34,188` unique Exp 15 candidates compiled cleanly.
  - Judge controls: `gold_faithful = 98.4%`, `mismatch = 0.0%`, `corrupt = 0.79% (1/126)`, `missing_judge = 0`, **`unparsed = 226 / 5,847 (3.87%)`** — **protocol deviation disclosed**: exceeds Exp 13's `2.0%` unparsed gate; full adversarial & optimistic sensitivity bounds are reported below alongside judge-independent `compile@1`.
  - Independent QA recompute (`qa/independent_recompute15.py`, separate bootstrap seed `54321`) matched `aggregate15.json` to **`2.78e-17`** on all 11 methods and **`0.00e+00`** on all 5 primary contrasts.
  - Two-account round-robin Reviewer-2 post-QA (`stanford-claude` + `vals-codex` `gpt-6.2-astra`) both returned **GO WITH CAVEATS** (`qa/post_qa_stanford_claude.md`, `qa/post_qa_vals_codex.md`).

## 1. Preregistered Verdicts (PREREG + Amendment A1)
- **H15a (Deconfounded compression beats random / length-matched random): SUPPORTED FOR ZSTD TARGET DICTIONARY; NOT FOR OLS-RESIDUALIZED GZIP.**
  - **`zstd_dict_lenstrat` vs `random`** (100-bin pool-length-stratified, KS = `0.012`, median 166 vs 167 tok): **`+1.92 pp`** `[+0.96, +3.15]`, **Holm `p < 0.0001`**, `3/3` seeds (`+1.24, +2.49, +2.02`), **W/L/T = 36 / 11 / 139**, `+49.1%` rel (clears both `+1.5 pp` and `+25%` rel bars; judge-free `compile@1` **`+6.27 pp`** `[+4.42, +8.27]`, Holm `p < 0.0001`, W/L/T = `93/23/70`). Survives 100% adversarial unparsed-label imputation (`+1.40 pp`, 95% CI `[+0.41, +2.65]`).
  - **`zstd_dict_gain` vs `length_matched_random`** (median 100 vs 104 tok, KS = `0.0736`): **`+1.85 pp`** `[+0.88, +3.00]`, **Holm `p < 0.0001`**, `3/3` seeds (`+2.42, +1.28, +1.85`), **W/L/T = 39 / 10 / 137**, `+35.9%` rel (judge-free `compile@1` **`+4.65 pp`** `[+3.26, +6.17]`, Holm `p < 0.0001`, W/L/T = `83/33/70`). Survives 100% adversarial unparsed-label imputation (`+1.47 pp`, 95% CI `[+0.53, +2.58]`).
  - **`ncd_ols_resid`** (pool-wide OLS-residualized gzip-6 NCD; heteroscedastic tail shifts top-2M median to 215 tok, 88.5% in deciles 6–10): **`4.42%`** `faithful@1` (`+0.53 pp` vs random, `p = 0.263`; `-0.73 pp` vs LMR; `-2.02 pp` vs raw ZIP-FIT, `p = 0.0004`) — **fails**, showing naive OLS residualization of heteroscedastic gzip NCD hurts performance.
- **H15b (Target-dictionary Zstd vs gzip ZIP-FIT): UNRESOLVED ON ACCURACY (NULL), DECISIVE WIN ON MEASURED CPU SELECTION TIME.**
  - Exploratory `zstd_dict_gain` (`7.00%`) vs `zipfit_gzip_l6` (`6.44%`): `+0.56 pp` `[-0.26, +1.42]`, `p = 0.182` (`3/3` seeds, W/L/T = `30/20/136`, not Holm-significant); `zstd_dict_lenstrat` (`5.81%`) vs `ncd_top_lenstrat` (`5.13%`): `+0.68 pp` `[-0.45, +1.78]`, `p = 0.226`. Measured CPU selection time was **~41x shorter** (`0.98 s` vs `40.6 s` on the 114,656-doc pool) with no observed loss in quality (no equivalence margin was pre-specified).
- **H15c (Dense Embedding-kNN — Gap c): BEATS RANDOM; SUPERIORITY OVER COMPRESSION IS UNSUPPORTED (AND WORSE ON `compile@1`).**
  - **`embedding_knn` vs `random`** (110M-param `BAAI/bge-base-en-v1.5`, naturally length-neutral `rho_len = -0.082`, KS = `0.039`): **`+1.74 pp`** `[+0.54, +3.16]`, **Holm `p = 0.0072`**, `3/3` seeds (`+1.34, +2.28, +1.58`), **W/L/T = 27 / 15 / 144**, `+44.5%` rel (judge-free `compile@1` **`+3.56 pp`**, Holm `p < 0.0001`).
  - **`embedding_knn` vs `zipfit_gzip_l6`**: **`-0.81 pp`** `[-2.06, +0.29]`, **Holm `p = 0.1600`** (`0/3` seeds positive for BGE, W/L/T = `20/32/134`, futility = True) on `faithful@1`, and **`-3.25 pp`** `[-5.32, -1.40]` (**Holm `p = 0.0004`**, `0/3` seeds) on deterministic Lean `compile@1`. Exploratory `embedding_knn` vs `zstd_dict_gain`: `-1.37 pp` `[-2.89, -0.09]`, raw `p = 0.033` (Holm exploratory `0.297`, `0/3` seeds). Note on cost framing: measured selection time was `155.7 s` on 1 GPU for the reusable 110M-param encoder vs `0.98 s` on CPU for the 52 KB target dictionary (different hardware and parameter scales).

## 2. Unified 11-Arm Method Table (`n = 186` ProofNet#-test, 3 seeds `[42, 43, 44]`, `autoImplicit false`)

| Method | Measured Selection Time | Med Tok | `faithful@1` [95% CI] | Per-seed `f@1` (%) | `compile@1` [95% CI] | `f@16` | `greedy_f` | Unparsed % of compiled |
|---|---|---:|---:|---|---:|---:|---:|---:|
| **`zstd_dict_gain`** | 0.98 s CPU | 100 | **7.00%** [4.40, 9.97] | 7.36, 6.99, 6.65 | **21.17%** [16.97, 25.65] | **21.51%** | **10.22%** | 3.81% (72/1,890) |
| **`zipfit_gzip_l6`** | 40.6 s CPU | 104 | **6.44%** [3.89, 9.42] | 6.52, 6.55, 6.25 | **19.47%** [15.41, 23.88] | 18.64% | 9.86% | 3.62% (63/1,738) |
| **`zstd_dict_lenstrat`** | ~1.0 s CPU | 166 | **5.81%** [3.46, 8.59] | 5.31, 5.91, 6.22 | **18.93%** [15.00, 23.16] | 18.28% | 6.81% | 4.32% (73/1,690) |
| **`embedding_knn`** | 155.7 s GPU | 171 | **5.63%** [3.15, 8.58] | 5.41, 5.71, 5.78 | 16.22% [12.44, 20.31] | 15.59% | 5.38% | 3.04% (44/1,448) |
| `gzip_level0_control` | CPU | 104 | 5.23% [2.92, 7.96] | 5.31, 5.41, 4.97 | 17.24% [13.29, 21.46] | 14.34% | 6.09% | 2.99% (46/1,539) |
| `length_matched_random` | CPU | 104 | 5.15% [2.91, 7.78] | 4.94, 5.71, 4.81 | 16.52% [12.89, 20.47] | 15.23% | 7.17% | 2.31% (34/1,475) |
| `ncd_top_lenstrat` | 40.6 s CPU | 166 | 5.13% [2.82, 7.91] | 4.91, 5.07, 5.41 | 18.25% [14.44, 22.40] | 15.41% | 6.09% | 3.25% (53/1,629) |
| `ncd_ols_resid` | 40.6 s CPU | 215 | 4.42% [2.33, 6.96] | 4.77, 4.10, 4.40 | 16.62% [13.00, 20.50] | 14.34% | 5.38% | 3.37% (50/1,484) |
| `random` | 0 s | 167 | 3.90% [1.98, 6.25] | 4.07, 3.43, 4.20 | 12.66% [9.45, 16.15] | 12.90% | 4.48% | 4.07% (46/1,130) |
| `ncd_bottom_lenstrat` | 40.6 s CPU | 166 | 1.29% [0.50, 2.31] | 0.94, 1.55, 1.38 | 5.76% [4.00, 7.71] | 6.99% | 2.15% | 4.09% (21/514) |
| `base` (untuned 7B) | — | — | 0.13% [0.00, 0.30] | 0.13 | 0.50% [0.24, 0.84] | 1.61% | 0.00% | 0.00% (0/15) |

## 3. Primary Holm-Controlled Contrasts (Amendment A1, 5 Contrasts, 10,000 Bootstrap Resamples)

| Primary Contrast (`A - B`) | `faithful@1` delta [95% CI] | Holm `p` | Seeds (pp) | W / L / T (186) | Adversarial Unparsed CI95 | `compile@1` delta [95% CI] (Holm `p`) |
|---|---:|---:|---|---|---|---:|
| `zstd_dict_gain` - `length_matched_random` | **+1.85 pp** [+0.88, +3.00] | **<0.0001** | +2.42, +1.28, +1.85 | 39 / 10 / 137 | **+1.47 pp** [+0.53, +2.58] | **+4.65 pp** [+3.26, +6.17] (<0.0001) |
| `zstd_dict_lenstrat` - `random` | **+1.92 pp** [+0.96, +3.15] | **<0.0001** | +1.24, +2.49, +2.02 | 36 / 11 / 139 | **+1.40 pp** [+0.41, +2.65] | **+6.27 pp** [+4.42, +8.27] (<0.0001) |
| `embedding_knn` - `random` | **+1.74 pp** [+0.54, +3.16] | **0.0072** | +1.34, +2.28, +1.58 | 27 / 15 / 144 | +1.22 pp [-0.00, +2.62] | **+3.56 pp** [+1.74, +5.48] (<0.0001) |
| `zstd_dict_gain` - `zstd_dict_lenstrat` | +1.19 pp [+0.10, +2.45] | 0.0608 | +2.05, +1.08, +0.44 | 32 / 19 / 135 | +0.37 pp [-0.76, +1.64] | **+2.24 pp** [+0.68, +3.98] (0.0028) |
| `embedding_knn` - `zipfit_gzip_l6` | -0.81 pp [-2.06, +0.29] | 0.1600 | -1.11, -0.84, -0.47 | 20 / 32 / 134 | -1.51 pp [-2.99, -0.22] | **-3.25 pp** [-5.32, -1.40] (0.0004) |

## 4. Exploratory Contrasts (Clearly Separated per Amendment A1)

| Exploratory Contrast (`A - B`) | `faithful@1` delta [95% CI] | Raw `p` / Holm_exp | Seeds (pp) | W / L / T |
|---|---:|---:|---|---|
| `embedding_knn` - `zstd_dict_gain` | -1.37 pp [-2.89, -0.09] | 0.0330 / 0.2970 | -1.95, -1.28, -0.87 | 18 / 40 / 128 |
| `zstd_dict_gain` - `zipfit_gzip_l6` | +0.56 pp [-0.26, +1.42] | 0.1824 / 1.0000 | +0.84, +0.44, +0.40 | 30 / 20 / 136 |
| `zstd_dict_lenstrat` - `ncd_top_lenstrat` | +0.68 pp [-0.45, +1.78] | 0.2264 / 1.0000 | +0.40, +0.84, +0.81 | 32 / 15 / 139 |
| `embedding_knn` - `zstd_dict_lenstrat` | -0.18 pp [-1.44, +1.11] | 0.7666 / 1.0000 | +0.10, -0.20, -0.44 | 20 / 29 / 137 |
| `embedding_knn` - `ncd_ols_resid` | +1.21 pp [+0.13, +2.46] | 0.0250 / 0.2500 | +0.64, +1.61, +1.38 | 28 / 19 / 139 |
| `ncd_ols_resid` - `zipfit_gzip_l6` | -2.02 pp [-3.39, -0.82] | 0.0004 / 0.0044 | -1.75, -2.45, -1.85 | 12 / 38 / 136 |
| `ncd_ols_resid` - `random` | +0.53 pp [-0.39, +1.50] | 0.2630 / 1.0000 | +0.71, +0.67, +0.20 | 21 / 17 / 148 |

## 5. Caveats & Scope Boundaries
- Single model (`Qwen2.5-7B`), single domain (`ProofNet#-test`, `n = 186`), 3 training/sampling seeds (bootstrap resamples problems, not pool draws).
- Judge unparsed rate (`226 / 5,847 = 3.87%`) breached Exp 13's `2.0%` gate; while both primary Zstd compression findings survive 100% adversarial imputation and are corroborated by judge-free Lean `compile@1`, re-judging the unparsed items (larger token budget) is recommended before journal submission.
- `length_matched_random` matched `zipfit_gzip_l6`'s histogram (median 104 tok) rather than `zstd_dict_gain`'s exact histogram (median 100 tok; KS = `0.0736`).
