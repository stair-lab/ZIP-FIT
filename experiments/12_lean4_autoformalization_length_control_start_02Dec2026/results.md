# Exp 12 results: Lean 4 autoformalization length-control test

Date: 12-03-2026

**As of 12-03-2026 03:00 PST.** All 21 cells finished on SNAP skampere3 (7 methods × seeds 42/43/44; Qwen2.5-1.5B LoRA r=64, 1,998,848 trained tokens per fine-tuned cell). Eval is ProofNet#-test (186 problems), with greedy plus 10 samples at T=0.8. The Lean 4 v4.18 + Mathlib compile ran over 34,107 unique candidates. Qwen3.6-27B judged 4,656 items blind (4,284 unique compiled candidates plus 372 judge-control items).

## Verdict under the preregistered rule (PREREG §6)

**H_AF is NOT SUPPORTED.** On faithful@1 (primary), ZIP-FIT gzip-6 minus length-matched random = **+0.59 pp, 95% CI [-0.25, +1.65]** (CI includes 0). ZIP-FIT minus BM25 = **+1.74 pp, CI [+0.54, +3.21]** (ZIP-FIT better). The rule needs both contrasts to exclude 0, so the result is NOT SUPPORTED. Neither gating control is better than ZIP-FIT, so it is not REFUTED.

Secondary (not gating):
- compile@1: ZIP-FIT − length-matched random +1.67 pp [-0.04, +3.32]; − BM25 +8.55 pp [+5.73, +11.54]; − random +4.89 pp [+2.69, +7.17].
- ZIP-FIT vs the gzip-0 length-only control: faithful@1 +0.25 pp [-0.34, +0.97], compile@1 +0.97 pp [-0.77, +2.63]. No detectable benefit from compression beyond length.
- ZIP-FIT vs plain random on faithful@1: +1.11 pp [+0.04, +2.44]. This is nominal only: raw p = 0.042, Holm-adjusted p = 0.168 within the faithful@1 family, so it is not significant after the preregistered correction. Of the BM25 contrasts, only faithful@1 survives Holm (p = 0.002). A random draw matched to ZIP-FIT's length distribution accounts for 0.52 of the 1.11 pp faithful@1 gap to random (≈47%, point estimates). On compile@1 it accounts for 3.23 of 4.89 pp (≈66%).
- ZIP-FIT is not the best selector here. DSIR has the highest faithful@k and compile@k point estimates (faithful@1 3.12 vs 2.89, compile@1 18.46 vs 16.67) and the lowest gold CE. DSIR vs ZIP-FIT: faithful@1 +0.23 pp [−0.14, +0.59] and compile@1 +1.79 pp [−0.02, +3.66], both not significant. compile@10 is +5.38 pp [+0.90, +10.04], significant but uncorrected and secondary.
- Selection diagnostics (`results/diagnostics/selection_summary.json`): ZIP-FIT's score has Spearman −0.82 with document length (gzip-0: −0.90). Its median selected document is 104 tokens versus 167 for random. Jaccard overlap with length-matched random is 0.24 (Exp 11 code: 0.84) and with gzip-0 is 0.47. The two selections differ substantially in content, yet we detect no downstream difference between them.

**Reading:** in both of the paper's domains, at this model scale and budget, we detect no advantage for ZIP-FIT over the length-matched controls. This is an underpowered null, not evidence of equivalence: the faithful@1 CI vs length-matched random still allows up to +1.65 pp on a base of about 2.3%. Unlike Exp 11, where the gzip-0 length control significantly beat ZIP-FIT, here ZIP-FIT is nominally (not significantly) ahead of both length controls.

## Per-method results (percent; mean over 3 seeds; 95% CI = problem-level bootstrap of the seed-averaged mean)

| Method | faithful@1 [95% CI] | compile@1 [95% CI] | faithful@10 | compile@10 | greedy compile | median stmt chars | CE gold (diagnostic) | docs |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `dsir` | 3.12 [1.45, 5.09] | 18.46 [14.71, 22.31] | 9.86 | 48.21 | 26.70 | 136 | 1.3762 | 16345 |
| `zipfit_gzip_l6` | 2.89 [1.22, 4.84] | 16.67 [13.03, 20.39] | 8.06 | 42.83 | 24.55 | 124 | 1.3960 | 18498 |
| `gzip_level0_control` | 2.63 [1.08, 4.53] | 15.70 [12.24, 19.35] | 6.99 | 43.01 | 23.12 | 115 | 1.4332 | 20978 |
| `length_matched_random` | 2.29 [0.99, 3.89] | 15.00 [11.61, 18.51] | 7.35 | 41.58 | 21.15 | 126 | 1.4411 | 18497 |
| `random` | 1.77 [0.70, 3.12] | 11.77 [8.87, 14.93] | 6.27 | 35.66 | 16.49 | 146 | 1.4102 | 10873 |
| `bm25` | 1.15 [0.41, 2.06] | 8.12 [6.18, 10.22] | 4.48 | 30.11 | 10.57 | 142 | 1.3792 | 12091 |
| `base` | 0.00 [0.00, 0.00] | 0.05 [0.00, 0.16] | 0.00 | 0.54 | 0.54 | 331 | 1.4721 | — |

Seed SDs, all pairwise paired-bootstrap rows and Holm p-values are in `results/results_aggregate_auto.md` and `results/aggregate.json`. The auto report heading says "PREREG §5" for the decision rule; it is §6 (a label typo in `aggregate.py`, left unedited so the file matches what the code produced).

## Controls (PREREG §5 thresholds)

- **Lean positive control:** 180/186 gold ProofNet# statements compile on Mathlib v4.18 (96.8%). This measures gold-reference compile success; it is not a hard ceiling, since other valid formulations could compile where the gold fails. The 6 failures have not been inspected. Mathlib-version drift is a hypothesis.
- **Lean negative control: 4/5 broken statements fail, but 1/5 compiles.** `theorem neg3 : ∀ n : NoSuchType, n = n` compiles because Lean's default `autoImplicit` treats the unknown `NoSuchType` as an auto-bound implicit type variable. This is correct Lean behavior and a flaw in how the control was designed, not an evaluator bug. The PREREG said all 5 must fail. This is recorded as a deviation (see PREREG §9 and DECISIONS D2). The consequence is that compile@k gives credit to statements with unbound identifiers. Whether this affects methods unequally was tested post hoc (sensitivity section below).
- **Judge controls:** gold-vs-gold 98.9% FAITHFUL (threshold ≥90%: pass). NL vs another problem's gold 0.0% FAITHFUL (threshold ≤10%: pass). So faithful@k is used as preregistered. These controls are coarse. They do not test near-miss or weakened formalizations, so the judge's false-positive rate on subtle errors is unmeasured. 59/4,656 replies (1.3%) had no parseable verdict and count as UNFAITHFUL. 58 of those are candidates, spread evenly across methods (by the methods that produced each statement: random 14, dsir 13, bm25 11, gzip0 9, zipfit 9, LMR 7).
- **Agent spot check (not human validation):** 5 randomly drawn FAITHFUL verdicts, read by the executing agent, all look like correct formalizations (e.g. nilpotent ⇒ `IsUnit (1 + x)`, `IsClosed s ∧ IsOpen s` for clopen). This sample is too small to estimate a false-positive rate, and no UNFAITHFUL verdicts were sampled.

## Caveats

- Faithful rates are very low (at most 3.12% faithful@1). Counting any seed, only 17–29 of 186 problems have at least one faithful sample per fine-tuned method (base: 0). So the CIs are wide and driven by few problems.
- The CIs come from a bootstrap over problems on seed-averaged scores. They condition on the 3 observed training seeds and the drawn samples, and do not include seed-to-seed training variance (seed SDs are in the auto report).
- The judge is an open-weight proxy with no human validation. One model size (1.5B), one budget (2M tokens).
- The base model rarely follows the zero-shot format (11% shape-ok), so the base row is a floor, not a fair comparison.
- The first judge attempt failed at 01:09 because another user's job took GPU 0 between the free-check and the vLLM start (OOM during memory profiling). At 02:44 the same judge, unchanged, was rerun on idle GPU 6 before any faithful results existed. Aggregation and QA were rerun after it. See PREREG §9.

## QA (12-03-2026)

- 21/21 cells × 186 problems × 10 samples present. Every fine-tuned cell trained 1,998,848 tokens.
- `qa/independent_recompute.py` rebuilds per-problem compile/faithful counts from the raw generations plus the compile and judge caches, with its own hashing and shape check. It ran on SNAP (`results/qa_recompute.json`) and again on a separate machine (`results/qa_recompute_box.json`). Both report 0 issues, and per-method means match `aggregate.json` exactly. Paired deltas match to within bootstrap noise.
- Every compiled candidate has a judge verdict (0 missing). No secrets in the committed files (pattern scan).
- Frontier review (codex-vals and claude-vals, D2). Both confirmed the verdict follows from PREREG §6 and returned COMMIT AFTER FIXES. Their fixes are applied here: Holm for random, the 47% vs 66% correction, null-not-equivalence wording, judge-control limits, the spot-check scope, and the DSIR wording. Both chose option (b), the `autoImplicit false` sensitivity analysis, which is reported below.

## Files

`results/`: `aggregate.json`, `results_aggregate_auto.md` (auto report), `per_method_bootstrap_ci.json`, `qa_recompute*.json`, `diagnostics/selection_summary.json`, `splits/proofnet_split.json`, `lean/controls.json`, `judge/controls.json`, `logs/`, `runs/<method>_seed<k>/{result.json,train_meta.json,log.txt}`, and `raw/exp12_raw_generations_compile_judge_caches.tgz` (all generations plus the compile and judge caches; SHA-256 01484e83…3a38).

## Post-hoc sensitivity: `autoImplicit false` (DECISIONS D2)

RUNNING as of 12-03-2026 03:25 PST. It rechecks every candidate and control that compiled, with `set_option autoImplicit false`, and reuses the cached judge verdicts. It cannot change the preregistered verdict. Results will be filled in here (`results/autoimplicit_sensitivity.json`).
