# Experiment 15 Preregistration: Length-Deconfounded Compression vs. Target-Dictionary Zstd & Dense Embedding-kNN

- **Date**: 2026-12-20
- **Owner**: Grok Bot (for Brando Miranda)
- **Status**: Preregistered before GPU training/evaluation
- **Repo**: `stair-lab/ZIP-FIT` (`experiments/15_deconfounded_compression_vs_embedding_knn_start_20Dec2026/`)

## 1. Motivation (Reviewer-2 Critical Questions)
Experiments 11-13 established that raw ZIP-FIT (gzip-6 NCD) has a severe negative length confound (Spearman rho = -0.820 with token length on the 114,656-doc Lean 4 pool; OLS R^2 = 0.726). Two decisive questions remain:
1. **Can compression-based selection be fixed?** Either by (a) algebraically removing length via OLS residualization (`ncd_ols_resid`), or (b) replacing gzip's 32 KB LZ77 window with a learned target dictionary (`zstd --train` normalized compression gain, both raw `zstd_dict_gain` and 100-bin length-stratified `zstd_dict_lenstrat`).
2. **Missing modern baseline (Gap c):** How do raw and deconfounded compression selectors compare against a modern dense semantic retrieval baseline (`embedding_knn`, `BAAI/bge-base-en-v1.5`, CLS-pooled L2-normalized mean top-10 cosine similarity)?

## 2. Frozen Setup (Byte-for-Byte Identical to Exp 13)
- **Pool**: 114,656 Lean 4 docs (21.07M tokens; Lean-Workbook + Herald_statements), disjoint from eval.
- **Target / Eval split**: ProofNetSharp `target_valid.jsonl` (target) vs `eval_test.jsonl` (186 held-out test problems, zero target=eval leakage).
- **Model & Training**: `Qwen/Qwen2.5-7B`, LoRA r=64, lr=2e-4, 2M token budget, 3 seeds (42, 43, 44).
- **Generation**: Greedy + n=16 samples at T=0.8, max 256 tokens, vLLM bfloat16.
- **Verification & Judge**: Lean 4 v4.18 + Mathlib with `set_option autoImplicit false` (exact `lean_check.py`), semantic faithfulness judged by `Qwen3.6-27B` (exact `judge.py` + gold/hard-negative controls).

## 3. Arms
**4 new Exp 15 arms (x 3 seeds = 12 cells)**:
1. `zstd_dict_gain`: 52 KB Zstd target dictionary trained solely on `target_valid.jsonl`, scoring `(C_raw(x) - C_dict(x)) / C_raw(x)`. (Diagnostic: rho_len = -0.713, median 100 tok, wall-clock 0.98 s.)
2. `zstd_dict_lenstrat`: 100-bin pool-length-stratified `zstd_dict_gain` (KS = 0.012 vs random, median 166 tok).
3. `ncd_ols_resid`: OLS length-residualized gzip-6 NCD (`score ~ 1 + log(L) + L + log(L)^2`, R^2 = 0.726, overall rho_len = -0.063; note heteroscedasticity shifts top-2M median to 215 tok, tested explicitly alongside Exp 13's quantile-stratified `ncd_top_lenstrat`).
4. `embedding_knn`: `BAAI/bge-base-en-v1.5` top-10 target cosine similarity (naturally length-neutral: rho_len = -0.082, median 171 tok, KS = 0.039 vs random, Jaccard 0.846 with length-matched variant, wall-clock 155.7 s on 1 GPU).

**Compared apples-to-apples against Exp 13's 6 arms (x 3 seeds) + untuned `base` (19 cells)**:
`zipfit_gzip_l6`, `length_matched_random`, `gzip_level0_control`, `random`, `ncd_top_lenstrat`, `ncd_bottom_lenstrat`, `base`.

## 4. Primary Metric, Statistical Tests, and Pass/Fail Criteria
- **Primary metric**: `faithful@1` (compiles with `autoImplicit false` AND judged faithful by `Qwen3.6-27B`), averaged over 16 samples x 186 test problems x 3 seeds.
- **Secondary metrics**: `compile@1`, greedy `faithful`, greedy `compile`, selection wall-clock throughput.
- **Inference**: 10,000-resample paired bootstrap over the 186 test problems (seed-averaged per problem), two-sided p-values with Holm-Bonferroni correction across the primary comparison family, plus 3/3 seed sign-consistency and learning gate (beats untuned `base`).
- **Superiority rule**: Beats comparator by >= +1.5 pp AND >= 25% relative gain (with 5% faithful@1 floor), Holm p < 0.05, and 3/3 seeds agree in direction.
- **Hypotheses**:
  - **H15a (Deconfounded compression)**: `zstd_dict_lenstrat` or `ncd_ols_resid` beats both `random` and `length_matched_random` under the superiority rule.
  - **H15b (Target dictionary vs gzip)**: `zstd_dict_gain` beats `zipfit_gzip_l6`, or `zstd_dict_lenstrat` beats `ncd_top_lenstrat`.
  - **H15c (Embedding-kNN - Gap c)**: `embedding_knn` beats `zipfit_gzip_l6`, `zstd_dict_gain`, `zstd_dict_lenstrat`, `ncd_ols_resid`, and `length_matched_random`.
