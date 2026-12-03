# ZIP-FIT Phase 1 results (corrected evaluator)

Date: 12-02-2026

**As of 12-02-2026 22:00 PST.** All 33 corrected cells finished (Sherlock array `54268564_[0-32]`, aggregation `54268569`; all COMPLETED 0:0). Harvested read-only through `sherlockctl` on 12-02-2026 (no Duo, no new Sherlock jobs). Model `Qwen/Qwen2.5-1.5B`, LoRA r=64, 1,998,848 trained tokens per fine-tuned cell, seeds 42/43/44, eval on the 82 held-out HumanEval-B problems (n=20 samples, T=0.8).

## Verdict under the preregistered rule (PREREG.md §4)

**H\* is NOT SUPPORTED.** ZIP-FIT gzip-6 beats BM25 (+5.39 pp Pass@1, 95% CI [+3.64, +7.24]) but does not beat length-matched random (−1.00 pp, CI [−2.44, +0.43]). The point estimate favors length-matched random. Neither control is better with a CI excluding 0, so it is NOT SUPPORTED rather than REFUTED for length-matched random.

Secondary (not gating): the gzip level-0 control (store-only gzip: no compression happens, so its NCD score is a function of byte lengths only; Spearman vs token length −0.96) beats ZIP-FIT gzip-6 by +2.42 pp (CI [+0.96, +3.90], Holm p = 0.0036). The symmetric ZIP-FIT variant (`zipfit_sym_gzip_l6`, ranked by its score after a linear residualization on log tokens; its raw score still has Spearman −0.90 with length) is 3.27 pp below ZIP-FIT gzip-6 and shows no significant difference from random (+0.77 pp, CI [−0.45, +1.99]). The ZIP-FIT score correlates with document length at Spearman −0.91, and the ZIP-FIT selection overlaps length-matched random at Jaccard 0.84 (seed 42 replicate; 95% of ZIP-FIT-selected documents come from the short Alpaca-instruction source, vs 93% for length-matched random and 37% for random). The gain of ZIP-FIT over random (+4.04 pp, CI [+2.48, +5.73]) is not distinguishable from a length effect: a random draw matched to ZIP-FIT's length distribution recovers all of it. This is correlational evidence (length was controlled by matching, not manipulated within ZIP-FIT), and only length, not other lexical properties, was tested. Per PREREG §5 the revision is reframed around compression similarity acting as a cheap length filter on this pool.

## Per-method Pass@1 and Pass@10 (percent)

Mean over 3 seeds ± seed SD (ddof=1). The 95% CI is a problem-level bootstrap of the seed-averaged mean (10k resamples). The original aggregation table used population SD (ddof=0). That is why its ± values are slightly smaller. Means are identical.

| Method | Pass@1 | 95% CI | Pass@10 | 95% CI | docs | median doc tokens |
|---|---:|---|---:|---|---:|---:|
| `gzip_level0_control` | 37.66 ± 0.31 | [29.88, 45.51] | 66.18 ± 0.97 | [56.93, 75.23] | 16823 | 104.0 |
| `length_matched_random` | 36.24 ± 1.76 | [28.56, 44.09] | 64.42 ± 2.83 | [55.01, 73.74] | 16502 | 103.0 |
| `zipfit_gzip_l6` | 35.24 ± 0.74 | [27.58, 43.07] | 64.21 ± 3.18 | [54.88, 73.25] | 16610 | 103.0 |
| `zipfit_lz4_l0` | 33.35 ± 0.64 | [26.06, 40.96] | 63.89 ± 2.56 | [54.71, 72.93] | 16431 | 102.0 |
| `zipfit_sym_gzip_l6` | 31.97 ± 1.45 | [24.80, 39.45] | 63.50 ± 3.30 | [54.68, 72.18] | 8146 | 138.0 |
| `embedding_knn` | 31.44 ± 1.34 | [24.09, 39.04] | 61.00 ± 2.21 | [51.66, 70.12] | 11938 | 100.0 |
| `base` | 31.40 ± 1.27 | [24.23, 38.84] | 61.46 ± 2.67 | [52.42, 70.24] | — | — |
| `random` | 31.20 ± 1.05 | [24.04, 38.64] | 61.28 ± 1.46 | [52.04, 70.52] | 3828 | 471.5 |
| `char_ngram_tfidf` | 30.75 ± 0.59 | [23.50, 38.39] | 60.89 ± 1.64 | [52.02, 69.74] | 6399 | 120.0 |
| `dsir` | 30.30 ± 1.06 | [23.13, 37.70] | 62.26 ± 2.27 | [53.20, 71.00] | 14328 | 98.0 |
| `bm25` | 29.86 ± 1.18 | [22.85, 37.15] | 61.11 ± 1.55 | [52.07, 69.97] | 2749 | 914.0 |

## Paired differences vs ZIP-FIT gzip-6 (method − ZIP-FIT, pp)

| Method | ΔPass@1 | 95% CI | Holm p | ΔPass@10 | 95% CI |
|---|---:|---|---:|---:|---|
| `gzip_level0_control` | +2.42 | [+0.96, +3.90] | 0.0036 | +1.96 | [+0.02, +4.01] |
| `length_matched_random` | +1.00 | [-0.43, +2.44] | 0.1730 | +0.21 | [-1.77, +2.06] |
| `zipfit_lz4_l0` | -1.89 | [-3.29, -0.59] | 0.0084 | -0.32 | [-2.75, +2.09] |
| `zipfit_sym_gzip_l6` | -3.27 | [-4.80, -1.85] | <0.0001 | -0.71 | [-4.22, +2.81] |
| `embedding_knn` | -3.80 | [-5.61, -2.09] | <0.0001 | -3.22 | [-6.86, +0.08] |
| `base` | -3.84 | [-5.67, -1.97] | <0.0001 | -2.76 | [-6.47, +0.69] |
| `random` | -4.04 | [-5.73, -2.48] | <0.0001 | -2.94 | [-5.88, -0.27] |
| `char_ngram_tfidf` | -4.49 | [-6.24, -2.83] | <0.0001 | -3.32 | [-6.45, -0.45] |
| `dsir` | -4.94 | [-6.71, -3.27] | <0.0001 | -1.95 | [-5.49, +1.16] |
| `bm25` | -5.39 | [-7.24, -3.64] | <0.0001 | -3.10 | [-6.46, +0.12] |

## QA (12-02-2026)

- 33/33 cells present (11 methods × 3 seeds); every cell has the 82 frozen HumanEval-B IDs and n=20 samples per problem; every fine-tuned cell trained exactly 1,998,848 tokens. No failed seeds and no tracebacks in the 33 logs.
- Split check: A and B are disjoint (82/82, overlap 0). The B-ID SHA-256 recomputed from `splits/humaneval_split.json` matches the stored `a03fae10…6367`. The evaluator file on Sherlock matches the committed `train_and_eval.py` (SHA-256 `3d89b27a…c117`).
- Independent recompute (`final_executor_fix_11-30-2026/qa/independent_recompute.py`): it rebuilds unbiased pass@k from the per-problem (n, c) counts rather than trusting stored values, then reruns the paired bootstrap with a different RNG seed. Means and deltas match the Sherlock aggregate to <1e-13 pp. CI endpoints differ by ≤0.15 pp (Monte Carlo noise). Every decision is unchanged. All CIs quoted in this file are from the independent recompute. The verbatim aggregation report keeps its own, slightly different bootstrap draws.
- Frontier review (12-02-2026, two independent reviewers: Claude via the Vals Claude lane and GPT-6 Astra via the Vals Codex lane): it confirmed the verdict follows the rule and flagged two prose CIs copied from the Sherlock report, causal wording, an unfair comparator and Holm-floor formatting. Codex additionally flagged the "length-residualized" label (the raw symmetric score still has Spearman −0.90 with length) and "within noise" wording. All were fixed in this version. Prompts and replies are in `final_executor_fix_11-30-2026/qa/frontier_review/`.
- No secrets in harvested files (pattern scan for HF/OpenAI/GitHub/AWS keys).

## Files

- `final_executor_fix_11-30-2026/results_aggregate_job_54268569.md`: the aggregation job's own report (verbatim).
- `final_executor_fix_11-30-2026/aggregate.json`, `runs/<method>_seed<k>/{result.json,log.txt}`, `job_ids.txt`.
- `final_executor_fix_11-30-2026/diagnostics/selection_summary.json`: pool stats, per-selector length stats, Spearman(score, length), Jaccard matrix.
- `final_executor_fix_11-30-2026/qa/independent_recompute.{py,json}`.

---

## Earlier status notes (kept for provenance)

### ZIP-FIT Phase 1 evaluator check (11-30-2026)

Date: 11-30-2026

**As of 11-30-2026 (Pacific):** The original 33-cell execution completed, but its HumanEval-B pass scores are invalid. The corrected evaluator passed its controls. Sherlock accepted the corrected 33-cell rerun.

All 33 receipts contain the 82 preregistered HumanEval-B problems. A T3 Code thread using Grok 4.7 reproduced the archived aggregation. Pass@1 and Pass@10 were zero for every method, including the untuned base model. That pattern triggered a positive-control check on the same Sherlock Python environment.

| Sherlock executor | Canonical solutions passed (expected 82/82) | Trivial return-None solutions passed (expected 0/10) |
| --- | ---: | ---: |
| Original | 0/82 | 0/10 |
| With the module library path preserved | 82/82 | 0/10 |

With the original subprocess environment, Python exited **127** while loading `libpython3.12.so.1.0`. Adding the module's `LD_LIBRARY_PATH` allowed the same executable to start. The corrected executor preserves that path and checks a canonical solution before generating predictions. The original zero scores cannot decide the preregistered selector hypothesis.

- Original Sherlock jobs: selection `54141240`, training/evaluation `54141241_[0-32]`, aggregation `54141242`.
- Original analysis receipts: 11 methods × 3 seeds × 82 held-out problems. Read-only replay differed from the stored report only in its timestamp.
- Original and corrected control receipts: [original executor](https://github.com/brando90/sherlock-agent-bridge/actions/runs/46579062167) and [corrected executor](https://github.com/brando90/sherlock-agent-bridge/actions/runs/46579362269).
- Rerun uses the same Qwen2.5-1.5B model, frozen selections and split, 33 cells, and training/evaluation settings. It writes to a new directory and uses at most four Slurm-assigned GPUs, one per cell, capped at 30 minutes per cell. No paid model calls are scheduled.

#### Corrected run submitted (11-30-2026)

**As of 11-30-2026 (Pacific):** Array `54268564_[0-32%4]` and aggregation job `54268569` were verified in the queue. Output root is `/scratch/users/brando9/zipfit_p1/out_executor_fix_11-30-2026`. Corrected experimental scores are pending. [Sherlock submission receipt](https://github.com/brando90/sherlock-agent-bridge/actions/runs/46579554796) · [Companion Google Doc](https://docs.google.com/document/d/1ieB9u0YtNcj7OsyedxpT_1OgF9kTjIxICyaQjUvwTyg/edit?usp=drivesdk)
