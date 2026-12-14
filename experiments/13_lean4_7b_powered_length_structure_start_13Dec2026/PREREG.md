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

### A1 — 12-13-2026 ~23:00 PST, mega-QA D1 (agy Gemini high effort + cursor-agent; both "GO WITH CHANGES"), BEFORE any generation, compile, judge or metric output was read
Only analysis/evaluation-side changes; arms, selections and training are unchanged. Implemented in `aggregate13.py`, `judge.py`, `run13.py`.
1. **Untuned base eval added** (`base`, Qwen2.5-7B, seed 42, same generation/compile/judge). **Learning gate:** a verdict other than INVALID needs at least one trained arm beating base on faithful@1 (95% CI > 0) OR every trained arm having lower gold CE than base.
2. **Refutation by non-superiority, not two-sided TOST.** For each contrast A − B on faithful@1: FUTILE iff the one-sided 95% upper bound (= 90% CI upper) of the absolute difference is < +1.5 pp AND the one-sided 95% upper bound of the relative lift (A − B)/B, computed inside each bootstrap resample, is < +25%, AND B's faithful@1 ≥ 5% (floor gate; below 5% the contrast is "floor-censored" and cannot be FUTILE). Two-sided TOST (±1.5 pp) is reported only.
3. **Mutually exclusive calls per contrast, in this order:** INVALID (any control fails or no learning) → WIN (95% CI > 0 and all 3 per-seed paired differences > 0; WIN-SMALL if also FUTILE, i.e. significant but below the practical margin) → LOSS (95% CI < 0; Holm over the two H13a contrasts for this disjunctive call) → FUTILE → INCONCLUSIVE.
4. **H13a:** CONFIRMED iff both contrasts are WIN (intersection–union test, no Holm needed); CONFIRMED-SMALL iff both are WIN or WIN-SMALL; REFUTED if either is LOSS or either is FUTILE; else INCONCLUSIVE.
5. **H13b:** the only gating contrast is ncd_top − ncd_bottom (same calls). ncd_top − random is a secondary qualifier: if top is not significantly above random, H13b is labelled "bad-tail filtering only" and cannot support the overall CONFIRMED.
6. **Overall H13:** CONFIRMED iff H13a = CONFIRMED and H13b = CONFIRMED without the bad-tail label; REFUTED if H13a or H13b is REFUTED; else INCONCLUSIVE. H13a and H13b are always reported separately. H13a is a protocol replication of Exp 12's selections (same frozen selections, new model/protocol); H13b is the new confirmatory test.
7. **Estimand of H13b:** the total effect of within-length NCD rank, including the source shift it induces. Pre-results source shares (Lean-Workbook fraction): zipfit 24.0%, gzip-0 32.4%, length-matched random 19.2–19.6%, random 11.5–11.9%, ncd_top 16.4%, ncd_bottom 2.6%. Token-length medians: zipfit 104, LMR 104, gzip-0 94, random 166–168, top 166, bottom 166 (KS top vs bottom 0.005). Jaccard top/bottom 0, top/zipfit 0.26. So H13b can say "not length alone"; it cannot say "structure beyond source".
8. **Extra judge control:** hard negatives = each gold statement with one meaning-changing edit (≤↔<, ≥↔>, ∀↔∃, ≠→=, ∧→∨). Reported (expected FAITHFUL ≤ 20%); exploratory, not gating.
9. **Flags (reported):** a faithful@1 WIN with a negative compile@1 point estimate is flagged as judge-driven. Unparsed judge outputs count as UNFAITHFUL (unchanged). Per-seed paired differences are reported for every contrast.
10. Not adopted (logged in DECISIONS.md): relative-only or odds-ratio-only margins (Cursor suggested OR primary; Gemini argued against relative-only); a human/second-family judge audit (deferred, listed in publishability checklist).

