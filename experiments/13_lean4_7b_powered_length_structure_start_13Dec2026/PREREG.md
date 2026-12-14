# Exp 13 preregistration: powered Lean 4 length-control test + within-length NCD intervention

Written 12-13-2026 ~22:50 PST, before any Exp 13 training, generation, compile or judge output exists. Author: Grok Bot executor for Brando Miranda (overnight, Brando asleep; decisions by mega-QA consensus, logged in DECISIONS.md).

## 1. Why
Exp 11 (HumanEval, code) and Exp 12 (Lean 4, Qwen2.5-1.5B) both found no ZIP-FIT advantage over length-matched controls, but Exp 12 was underpowered (faithful@1 base rate ~2-3%; ZIP-FIT − length-matched random +0.59 pp [−0.25, +1.65]). Exp 13 closes gaps (a), (b) and (d) from the review in one run:
- (a) bigger model (Qwen2.5-7B), more samples per problem (16), autoImplicit off by default, TOST equivalence with a preregistered margin;
- (b)+(d) a within-length intervention: top-NCD vs bottom-NCD documents at an identical length profile, so length cannot separate the arms.

## 2. Hypothesis under test (Brando's main hypothesis)
ZIP-FIT gzip-NCD selection beats strong controls, especially length-matched random, because it captures target-aligned structure, not just length.
- **H13a:** ZIP-FIT (gzip-6) > length-matched random AND > gzip level-0 (length-only) control on faithful@1.
- **H13b:** Within matched length, top-NCD documents > bottom-NCD documents on faithful@1.

## 3. Design (everything not listed is identical to Exp 12 and reuses its code)
- Pool, decontamination, ProofNet# split (target = valid 185, eval = test 186), token budget 2,000,000 and the frozen Exp 12 selections for zipfit_gzip_l6, gzip_level0_control, length_matched_random (seeds 42/43/44) and random (42/43/44) are copied byte-for-byte from Exp 12 (`select13.py` asserts the recomputed ZIP-FIT selection is identical).
- New arms (`select13.py`): pool split into 100 token-length quantile bins; per-bin token quota = budget × (bin's share of pool tokens), i.e. the random arm's length profile. `ncd_top_lenstrat` fills each bin's quota with that bin's highest ZIP-FIT scores, `ncd_bottom_lenstrat` with the lowest. Deterministic (one selection), trained with 3 seeds.
- Arms (6) × training seeds {42, 43, 44} = 18 cells: zipfit_gzip_l6, length_matched_random, gzip_level0_control, random, ncd_top_lenstrat, ncd_bottom_lenstrat.
- Model: Qwen/Qwen2.5-7B (base), LoRA r=64 α=128 on all linear layers, lr 2e-4, seq 1024, micro-batch 4 × grad-accum 4 (same 16 × 1024 effective batch as Exp 12), steps = budget / (1024·16) — the Exp 11 trainer unchanged.
- Generation (vLLM): greedy + n=16 samples at T=0.8, top-p 0.95, max 256 tokens, same prompt and extraction as Exp 12.
- Lean 4 v4.18 + Mathlib compile with `set_option autoImplicit false` inserted after the header for **every** candidate and control.
- Judge: Qwen3.6-27B, same blinded prompt and controls as Exp 12; only compiled candidates are judged.
- Compute: SNAP skampere3 only, shared GPUs used only when ≥72 GB is free (≥80 GB for the judge); never other users' processes.

## 4. Controls (must pass, else results flagged)
- Lean positive: ≥ 170/186 gold statements compile with autoImplicit off. Lean negative: 5/5 broken statements fail.
- Judge: gold-vs-gold ≥ 90% FAITHFUL; mismatched gold ≤ 5% FAITHFUL; unparsed ≤ 2%.
- Selection: top vs bottom lenstrat token-length KS statistic ≤ 0.05 (length really matched).

## 5. Metrics
Primary: **faithful@1** = per problem, fraction of the 16 samples that compile AND are judged faithful; averaged over the 3 training seeds per problem; mean over 186 problems. Secondary: compile@1, faithful@16, compile@16, greedy faithful/compile, CE of gold (diagnostic).

## 6. Statistics and decision rules
Paired bootstrap over the 186 problems (10,000 resamples, seed 0) on the seed-averaged per-problem difference; 95% percentile CI for superiority, 90% CI for TOST.
- **6.1 Equivalence margin:** δ = 1.5 pp absolute on faithful@1 (chosen before data as the smallest gain that would justify ZIP-FIT over a free length filter; Exp 12's whole ZIP-FIT − random gap was 1.1 pp).
- **6.2 H13a** (Holm over the 2 faithful@1 contrasts ZIP-FIT − length_matched_random and ZIP-FIT − gzip_level0_control): CONFIRMED if both 95% CIs exclude 0 in ZIP-FIT's favour and Holm p < 0.05; REFUTED if either length control is significantly better, or if both contrasts are TOST-equivalent (90% CI inside ±δ); otherwise INCONCLUSIVE.
- **6.3 H13b** (Holm over ncd_top − ncd_bottom and ncd_top − random on faithful@1; gating contrast = top − bottom): CONFIRMED if top − bottom 95% CI excludes 0 in top's favour with Holm p < 0.05; REFUTED if bottom is significantly better or top − bottom is TOST-equivalent; else INCONCLUSIVE.
- **Overall H13:** CONFIRMED iff H13a and H13b are both CONFIRMED; REFUTED if H13a is REFUTED (noting H13b separately); otherwise INCONCLUSIVE.
- Exploratory (not gating): compile@1 versions of all contrasts, gzip-0 − length-matched random, top/bottom vs random, CE gold.

## 7. Deviations
Any change after this file is committed is logged here with time and reason.
