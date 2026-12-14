# Exp 14 results: HumanEval 164-vs-82 target/eval leakage audit (CPU)

**As of 12-14-2026 00:05 PST. DONE** (v2, revised after QA D1: agy Gemini, verdict FIX, all items addressed). Ran on SNAP skampere3 CPU (64 workers, ~105 s). Script: `leakage_audit.py`. Raw numbers: `results/leakage_audit.json`. This is an exploratory audit with no preregistered decision rule. It covers gap (e) from the TMLR review list.

## Question
The original ZIP-FIT HumanEval experiments used HumanEval as the selection target and evaluated on the same 164 problems. Two questions:
- Does putting the eval problems in the target pull eval-overlapping documents into the training selection?
- If so, how much of the overlap comes from the target and how much from something else?

## Setup
- **Pool.** Exp 11's within-domain Python pool, exact-deduplicated and measured **before** 13-gram decontamination: 48,600 docs.
  - codeparrot-clean-valid: first 30k files, 29,988 kept, median 850 tokens.
  - python_code_instructions_18k_alpaca: 18,612 short exercises, median 107 tokens.
  - This is Exp 11's pool, not the legacy paper's training pool. The legacy pool was not reconstructed.
- **Split.** HumanEval uses Exp 11's frozen split: A = 82 target problems, B = 82 eval problems. The hashes were asserted equal to Exp 11's.
- **Overlap definition.** A document "overlaps" if it shares a word 13-gram (strict) or 10-gram (loose) with a HumanEval-B prompt + canonical solution. The strict test is also split into prompt-only matches and solution-only matches.
- **ZIP-FIT score.** The mean over targets of (1 − NCD(doc, one target)). Targets are scored one at a time and never concatenated, so the 32 KB DEFLATE window does not mute the target.
- **Selections**, all at the matched 2M Qwen2.5 token budget:
  - ZIP-FIT gzip-6 with three targets: all 164 (legacy, contains the eval set), A82 (disjoint, as in Exp 11), and B82 (eval only, the worst case).
  - gzip level-0 (a pure length filter).
  - Random, 3 seeds, on both the raw pool and the decontaminated pool.
  - Exp 11's actual setting: the 13-gram-decontaminated pool with target A82.

## Results (B = the 82 eval problems)

| Selection (2M tokens) | docs | overlapping B, 13-gram: count / % docs | % tokens in those docs | all-164 13-gram % | prompt / solution 13-gram % | B 10-gram % | alpaca share | B13 rate within alpaca |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ZIP-FIT, target all 164 (legacy) | 17,223 | 846 / 4.91% | 5.45% | 7.07% | 2.91 / 2.00 | 13.16% | 97.1% | 5.02% |
| ZIP-FIT, target A82 (disjoint) | 17,212 | 846 / 4.92% | 5.46% | 7.08% | 2.92 / 1.99 | 13.18% | 97.1% | 5.02% |
| ZIP-FIT, target B82 (eval only) | 17,233 | 845 / 4.90% | 5.43% | 7.06% | 2.90 / 2.00 | 13.14% | 97.1% | 5.01% |
| gzip level-0 (length only) | 17,460 | 837 / 4.79% | 5.25% | 6.88% | 2.82 / 1.96 | 12.81% | 98.9% | 4.85% |
| random, raw pool (3 seeds) | 3,859–3,934 | 88–101 / 2.28–2.57% | 1.03–1.23% | 3.19–3.55% | 1.4–1.5 / 0.9–1.0 | 6.25–6.43% | 37–40% | 4.9–5.7% |
| random, decontaminated pool (3 seeds) | 3,789–3,883 | 0 (by construction) | 0 | 0 | 0 / 0 | 3.40–4.17% | 37% | 0 |
| Exp 11 setting (decontaminated, target A82) | 16,610 | 0 (by construction) | 0 | 0 | 0 / 0 | 7.68% (2.08× decontaminated random) | 95.3% | 0 |

Pool base rates for B 13-gram overlap: codeparrot 0.60%, alpaca 4.67%.

How similar the selections are:
- ZIP-FIT scores computed against the eval half and against the disjoint half have **Spearman 0.9999**. The two selections overlap with **Jaccard 0.992–0.997**.
- ZIP-FIT and gzip-0 selections: **Jaccard 0.92**, score Spearman 0.93.
- ZIP-FIT score vs document length: **Spearman −0.91** (gzip-0: −0.96).

## Reading
1. **Within HumanEval, the choice of target problems does not change what ZIP-FIT selects from this pool.** We swapped the target between the disjoint 82, the eval 82 and all 164. The ranking stayed the same (Spearman 0.9999). So the legacy "target = eval" design is not a measurable extra leakage channel here.
   - This only tests insensitivity between halves of the same benchmark. It does not show that ZIP-FIT ignores the target distribution in general.
2. **ZIP-FIT's selection has about twice the rate of eval-overlapping documents that random has**: 4.9% vs 2.4% of documents. At the fixed token budget that is ~9× the raw count (846 vs ~93), because ZIP-FIT picks 4.4× more, shorter documents.
   - **The whole enrichment comes from source mix.** ZIP-FIT and gzip-0 both take ~97–99% of their documents from the short Alpaca exercises, versus ~38% for random. Within Alpaca, ZIP-FIT's overlap rate (5.0%) is no higher than random's (4.9–5.7%) or the Alpaca pool's (4.7%).
   - So the overlap is a length-driven shift toward a HumanEval-like subpool. It is not instance-level target matching, and a pure length filter reproduces it.
3. **A ZIP-FIT-vs-random comparison on an undecontaminated pool has a contamination confound.** On Exp 11's undecontaminated pool:
   - 4.9% of ZIP-FIT's documents (5.5% of its tokens) share a 13-gram with the 82 eval problems, against ~1.1% of random's tokens.
   - Against all 164 problems the figure is 7.1%.
   - About 40% of these matches are solution text (2.0% of documents), not just prompt or signature boilerplate.
   - We did not measure the downstream pass@1 effect, and this pool is not the legacy one. So the legacy numbers *may* be inflated by contamination, and they should not be presented as clean.
   - Exp 11's decontamination removes strict overlap by construction. Loose (10-gram) overlap stays at 2.1× decontaminated random, which again reflects the shift toward the Alpaca subpool.
4. Combined with Exp 11, where gzip-0 beat ZIP-FIT on HumanEval-B, this points the same way. **On this within-domain Python pool, ZIP-FIT behaves largely like a length filter** (Jaccard 0.92 with gzip-0) that steers toward short, HumanEval-like exercises, and it is insensitive to which HumanEval problems form the target.

## Caveats
- We tested one pool and one benchmark. The Lean pool is more heterogeneous: there ZIP-FIT and gzip-0 overlap much less (Jaccard 0.47 in Exp 12), so the target may matter more. Exp 13's within-length arms test that.
- N-gram overlap is a proxy for leakage. It does not measure memorization.
- The legacy paper's exact training pool was not rebuilt.
