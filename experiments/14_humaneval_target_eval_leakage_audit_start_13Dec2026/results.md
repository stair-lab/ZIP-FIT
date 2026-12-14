# Exp 14 results: HumanEval 164-vs-82 target/eval leakage audit (CPU)

**As of 12-13-2026 23:50 PST. DONE.** Ran on SNAP skampere3 CPU (64 workers, 100 s). Script: `leakage_audit.py`; raw numbers: `results/leakage_audit.json`. Exploratory audit (no preregistered decision rule); requested gap (e) from the TMLR review list.

## Question
The original ZIP-FIT HumanEval experiments used HumanEval itself as the selection target and evaluated on the same 164 problems. Does putting the eval problems in the target pull eval-overlapping documents into the training selection, and could that explain the original gains?

## Setup
- Pool: Exp 11's within-domain Python pool (codeparrot-clean-valid first 30k + python_code_instructions_18k_alpaca), exact-deduplicated, **before** 13-gram decontamination: 48,600 docs. HumanEval split = Exp 11's frozen A (82, target) / B (82, eval); hashes asserted equal.
- "Overlap with eval" = the document shares a word 13-gram (strict) or 10-gram (loose) with a HumanEval-B prompt + canonical solution. Pool base rates: 2.16% of docs (13-gram), 6.08% (10-gram).
- Selections at the matched 2M Qwen2.5 token budget: ZIP-FIT gzip-6 with target = all 164 (legacy: contains the eval set), = A82 (disjoint, Exp 11), = B82 (eval only, worst case); gzip level-0 (pure length); random × 3 seeds; and Exp 11's actual setting (13-gram-decontaminated pool, target A82).

## Results

| Selection (2M tokens) | docs | median tok | docs overlapping B (13-gram) | × random | B problems touched (13-gram) | docs overlapping B (10-gram) | × random |
|---|---:|---:|---:|---:|---:|---:|---:|
| ZIP-FIT, target = all 164 (legacy) | 17,223 | 102 | 4.91% | 2.06 | 32 | 13.16% | 2.07 |
| ZIP-FIT, target = A82 (disjoint) | 17,212 | 102 | 4.92% | 2.06 | 32 | 13.18% | 2.08 |
| ZIP-FIT, target = B82 (eval only) | 17,233 | 102 | 4.90% | 2.05 | 32 | 13.14% | 2.07 |
| gzip level-0 (length only) | 17,460 | 103 | 4.79% | 2.01 | 32 | 12.81% | 2.02 |
| random (mean of 3 seeds) | ~3,894 | ~454 | 2.39% | 1.00 | 18–23 | 6.34% | 1.00 |
| Exp 11 setting (decontaminated, target A82) | 16,610 | 103 | 0.00% | 0 | 0 | 7.68% | 1.21 |

Similarity of the selections themselves:
- ZIP-FIT scores computed against the eval set vs against the disjoint half: **Spearman 0.9999**; selections overlap with **Jaccard 0.992–0.997**.
- ZIP-FIT vs gzip-0 (length only) selection: **Jaccard 0.92**; score Spearman 0.93.
- ZIP-FIT score vs document length: **Spearman −0.91** (gzip-0: −0.96).

## Reading
1. **Using the eval problems as the target does not change what ZIP-FIT selects on this pool.** Swapping the target from the disjoint 82 to the eval 82 or all 164 leaves the ranking essentially unchanged (Spearman 0.9999). So the legacy "target = eval" design is not, by itself, a large leakage channel — but only because ZIP-FIT is almost insensitive to the target here.
2. **ZIP-FIT does select about 2× more eval-overlapping documents than random, but a pure length filter does the same** (4.9% vs 4.8% vs 2.4%). The extra overlap comes from preferring short snippets, which share common code n-grams with HumanEval more often. It is a length effect, not target matching.
3. **The legacy HumanEval numbers were measured without decontamination**, so ~5% of selected documents (~5.5% of tokens) shared a 13-gram with the eval problems, versus ~1% of random's tokens. That inflates a ZIP-FIT-vs-random comparison and should not be presented as clean. Exp 11 removes this: with decontamination, strict overlap is 0, and loose (10-gram) overlap is only 1.2× random.
4. Combined with Exp 11 (gzip-0 beat ZIP-FIT on HumanEval-B), this supports the length explanation: on code, ZIP-FIT ≈ a length filter that happens to be target-blind.

## Caveats
- One pool and one target domain (HumanEval). The Lean pool is more heterogeneous: there ZIP-FIT and gzip-0 overlap far less (Jaccard 0.47, Exp 12), so target sensitivity may be higher there. Exp 13's within-length arms test that directly.
- N-gram overlap is a proxy for leakage. It does not measure memorization of solutions.
