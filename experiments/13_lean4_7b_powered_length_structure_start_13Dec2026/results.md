# Experiment 13 Results: Powered 7B Lean 4 Autoformalization with Length-Stratified NCD Controls

- **Date completed**: 2026-12-21 (04:46 PST / 06:46 CST)
- **Model**: `Qwen/Qwen2.5-7B` (LoRA r=64, lr=2e-4, 2M token budget, 3 seeds [42, 43, 44], n=16 T=0.8 samples + greedy)
- **Benchmark**: ProofNet#-test (`n = 186` problems, disjoint from `target_valid`), Lean 4 v4.18 + Mathlib with `set_option autoImplicit false`, `Qwen3.6-27B` semantic faithfulness judge
- **Independent QA**: `qa/independent_recompute13.py` (separate bootstrap seed 12345) reproduced every method mean and contrast delta to `1e-6` (`qa/qa_recompute.json`). Two-account round-robin Reviewer-2 post-QA (`vals-codex` `gpt-6.2-astra` + `vals-claude` Opus 5.5) both returned **GO WITH CAVEATS** (`qa/post_qa_vals_codex.md`, `qa/post_qa_vals_claude.md`).

## 1. Preregistered Verdict vs. Scientific Conclusion
- **Strict PREREG (Amendment A1) Verdict: FAIL / DEVIATION (INVALID gate on unparsed judge rate + below 1.5 pp practical threshold).**
  1. **Unparsed judge gate breach (disclosed transparently):** `244 / 6,853` (`3.56%`) compiled items were unparsed by `Qwen3.6-27B` (PREREG gate required `<= 2.0%`), causing `aggregate13.py` to flag `judge controls`. All other controls passed cleanly: Lean positive controls `177/186` (`95.2%`), Lean negative controls `0/5`, judge gold faithful `98.4%`, mismatch `0.0%`, corrupt `0.79%` (`1/126`), learning gate vs untuned base PASSED (`+6.31 pp` faithful@1).
  2. **Effect size vs. 1.5 pp PREREG threshold:** `zipfit_gzip_l6` beat `length_matched_random` by `+1.29 pp` (95% CI `[+0.32, +2.37]`, Holm `p = 0.0066`, `3/3` seeds, `+25.0%` rel) and `gzip_level0_control` by `+1.21 pp` (95% CI `[+0.44, +2.05]`, Holm `p = 0.0024`, `3/3` seeds, `+23.1%` rel) — statistically significant and 3/3 seed-consistent, but point estimates are slightly below the preregistered `+1.5 pp` superiority bar.
- **Narrowed Scientific Conclusion (Reviewer-2 vetted):**
  - **Roughly half of ZIP-FIT's `+2.54 pp` gain over random (`6.44%` vs `3.90%`) is explained by length** (`length_matched_random` `5.15%`, `gzip_level0_control` `5.23%`, difference `+0.08 pp`, `p = 0.89`), and **the remaining `+1.21` to `+1.29 pp` is a small, statistically significant, 3/3-seed-consistent gain consistent with compressor structure beyond length**.
  - **Within fixed length bins (KS = 0.005), NCD ordering strongly separates useful from harmful data:** `ncd_top_lenstrat` (`5.13%` faithful@1, `18.25%` compile@1) beats `ncd_bottom_lenstrat` (`1.29%` faithful@1, `5.76%` compile@1) by **`+3.84 pp`** `[+1.84, +6.22]` (`p < 0.0001`, `3/3` seeds; **`+12.49 pp`** compile@1) and beats `random` (`3.90%`) by **`+1.23 pp`** `[+0.25, +2.41]` (`p = 0.0084`, `3/3` seeds; **`+5.59 pp`** compile@1). Note that `ncd_top_lenstrat` (`5.13%`) matches `length_matched_random` (`5.15%`), so raw ZIP-FIT (`6.44%`) benefits from *both* short-document length bias and within-length compression similarity.
  - **Unparsed sensitivity check (conservative against ZIP-FIT):** Unparsed rates are `3.62%` for `zipfit_gzip_l6` vs `2.31%` for `length_matched_random` and `2.99%` for `gzip_level0_control`. Defaulting unparsed to `False` is therefore conservative against ZIP-FIT; treating unparsed as `True` widens ZIP-FIT - LMR from `+1.29 pp` to **`+1.62 pp`** (`7.15%` vs `5.53%`), and deterministic Lean `compile@1` (zero judge involvement) confirms `+2.95 pp` `[+1.59, +4.39]` (`p < 0.0001`, `3/3` seeds) over LMR and `+2.23 pp` `[+1.16, +3.35]` over `gzip_level0_control`.

## 2. Main Method Table (`n = 186` ProofNet#-test, 3 seeds [42, 43, 44], `autoImplicit false`)

| Method | Seeds | `faithful@1` [95% CI] | `compile@1` [95% CI] | `faithful@16` | `compile@16` | `greedy_faithful` | `greedy_compile` | Docs | Unparsed % of compiled |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `zipfit_gzip_l6` | 3 | **6.44%** [3.89, 9.42] | **19.47%** [15.41, 23.88] | **18.64%** | **49.10%** | **9.86%** | **24.19%** | 18,498 | 3.62% (63/1,738) |
| `gzip_level0_control` | 3 | 5.23% [2.92, 7.96] | 17.24% [13.29, 21.46] | 14.34% | 45.16% | 6.09% | 20.79% | 20,978 | 2.99% (46/1,539) |
| `length_matched_random` | 3 | 5.15% [2.91, 7.78] | 16.52% [12.89, 20.47] | 15.23% | 46.42% | 7.17% | 18.82% | 18,497 | 2.31% (34/1,475) |
| `ncd_top_lenstrat` | 3 | 5.13% [2.82, 7.91] | 18.25% [14.44, 22.40] | 15.41% | 48.03% | 6.09% | 21.51% | 10,942 | 3.25% (53/1,629) |
| `random` | 3 | 3.90% [1.98, 6.25] | 12.66% [9.45, 16.15] | 12.90% | 36.92% | 4.48% | 15.05% | 10,873 | 4.07% (46/1,130) |
| `ncd_bottom_lenstrat` | 3 | 1.29% [0.50, 2.31] | 5.76% [4.00, 7.71] | 6.99% | 25.45% | 2.15% | 6.63% | 10,911 | 4.09% (21/514) |
| `base` (untuned 7B) | 1 | 0.13% [0.00, 0.30] | 0.50% [0.24, 0.84] | 1.61% | 6.45% | 0.00% | 0.00% | — | 0.00% (0/15) |

## 3. Primary Paired-Bootstrap Contrasts (10,000 resamples over 186 problems)

| Contrast (`A - B`) | `faithful@1` delta [95% CI] | `p` / Holm `p` | Per-seed `f@1` (pp) | `compile@1` delta [95% CI] | `compile@1` `p` |
|---|---:|---:|---|---:|---:|
| `zipfit_gzip_l6` - `length_matched_random` | **+1.29 pp** [+0.32, +2.37] | 0.0066 / **0.0066** | +1.58, +0.84, +1.44 (3/3) | **+2.95 pp** [+1.59, +4.39] | <0.0001 |
| `zipfit_gzip_l6` - `gzip_level0_control` | **+1.21 pp** [+0.44, +2.05] | 0.0012 / **0.0024** | +1.21, +1.14, +1.28 (3/3) | **+2.23 pp** [+1.16, +3.35] | <0.0001 |
| `zipfit_gzip_l6` - `random` | **+2.54 pp** [+1.28, +4.07] | <0.0001 | 3/3 positive | **+6.81 pp** [+4.68, +9.09] | <0.0001 |
| `ncd_top_lenstrat` - `ncd_bottom_lenstrat` | **+3.84 pp** [+1.84, +6.22] | <0.0001 | +3.97, +3.53, +4.03 (3/3) | **+12.49 pp** [+9.39, +15.78] | <0.0001 |
| `ncd_top_lenstrat` - `random` | **+1.23 pp** [+0.25, +2.41] | 0.0084 | +0.84, +1.65, +1.21 (3/3) | **+5.59 pp** [+3.53, +7.72] | <0.0001 |
| `gzip_level0_control` - `length_matched_random` | +0.08 pp [-0.85, +1.08] | 0.8884 | mixed | +0.72 pp [-0.71, +2.18] | 0.3168 |

## 4. Limitations & Caveats (from 2-Account Reviewer-2 Post-QA)
- One model (`Qwen2.5-7B`), one domain/benchmark (`ProofNet#-test`, `n = 186`), 3 training seeds (bootstrap resamples problems only, not training seeds).
- Absolute `faithful@1` is low (`6.44%`, near the 5% floor), and `244/6,853` (`3.56%`) compiled items were unparsed by `Qwen3.6-27B` (single judge, no human audit yet).
- Positive compile controls `177/186` (`95.2%`) indicate ~9 gold statements do not compile under `autoImplicit false`, bounding the ceiling at ~95%.
