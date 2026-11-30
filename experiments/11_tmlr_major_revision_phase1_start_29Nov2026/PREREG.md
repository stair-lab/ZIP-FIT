# PREREG — ZIP-FIT Phase 1: disjoint HumanEval, within-domain pool, all critical baselines

**Doc link:** <https://github.com/stair-lab/ZIP-FIT/blob/main/experiments/11_tmlr_major_revision_phase1_start_29Nov2026/PREREG.md>
**Frozen:** 11-29-2026 (PT), before any selection or fine-tuning in this folder was run on the cluster. Owner: Grok Bot (zipfit) for Brando Miranda.
**Addresses:** TMLR #10742 AE + reviewers 6hRP / gHwi / Rh92 (random baseline, test leakage, downstream metrics, multiple seeds + CIs, trivial-baseline controls, gzip level-0 artifact). See `../09_tmlr_10742_major_revision_start_29Nov2026/REVISION_PLAN.md`.
**Folder number:** `11_` because `04_` … `10_` already exist on `main`.

## 1. Hypothesis (H*, falsifiable)

At a fixed fine-tuning token budget, on a within-domain Python source pool (no C4/WikiText), ranking candidates by ZIP-FIT compression similarity to a target set (HumanEval-A) yields higher **downstream** Pass@1 on a **disjoint** held-out split (HumanEval-B) than (i) length-matched random selection and (ii) BM25 lexical retrieval.

## 2. Frozen data

- **HumanEval split** (`splits/humaneval_split.json`): sorted `task_id` strings, `random.Random(0).shuffle`, first 82 → **A** (selection target only), remaining 82 → **B** (evaluation only). Zero overlap (asserted).
  - A ids SHA-256 `338abeb20e259f7cda0635d26f39855a539254e3f22f89cdfc2faf6cc5949579`; A content (prompt+canonical) SHA-256 `937940613b877d041faec8c90c7d64ca4773e6df0062ff012c52ffb5b1425bb7`
  - B ids SHA-256 `a03fae10ce297f324dfba722d899486ee081d3b9c326058312dbb9b70d896367`; B content SHA-256 `8522c34685a88f1bae785df5f63ce58b51511db5a9171afdb73abf58bb00b459`
  - A = HumanEval/{1,2,3,5,7,10,14,16,17,18,24,25,26,29,30,34,36,37,38,39,40,42,45,47,49,50,55,59,60,62,67,70,71,72,76,77,78,80,83,85,88,89,90,94,98,99,101,102,103,104,106,109,110,112,113,115,116,117,118,122,124,127,128,129,133,137,138,139,140,141,142,143,144,146,147,149,150,151,152,153,159,162}
  - B = HumanEval/{0,4,6,8,9,11,12,13,15,19,20,21,22,23,27,28,31,32,33,35,41,43,44,46,48,51,52,53,54,56,57,58,61,63,64,65,66,68,69,73,74,75,79,81,82,84,86,87,91,92,93,95,96,97,100,105,107,108,111,114,119,120,121,123,125,126,130,131,132,134,135,136,145,148,154,155,156,157,158,160,161,163}
  - `select_and_diagnose.py` asserts these four hashes at run time.
- **Source pool** (within-domain Python only): first 30,000 files of `codeparrot/codeparrot-clean-valid` + all 18,612 rows of `iamtarun/python_code_instructions_18k_alpaca` (instruction as a `#` comment + code). Each doc truncated to 4,096 chars; docs < 64 chars dropped; exact dedup on whitespace-normalised SHA-256; **decontaminated against all 164 HumanEval problems** (drop any doc sharing a 13-gram of word/punct tokens with any HumanEval prompt+canonical solution). MBPP is **not** in the pool (kept clean for a later held-out eval). Counts are written to `diagnostics/selection_summary.json`.

## 3. Selectors (all at the same budget: 2,000,000 Qwen2.5 tokens, docs truncated to 1,024 tokens)

Greedy fill down each method's ranking until the budget is reached. Stochastic selectors use selection seeds 42/43/44 (paired with training seed).

| Method | Definition |
|---|---|
| `random` | uniform permutation |
| `length_matched_random` | random docs drawn from the same 20 token-length quantile bins as the `zipfit_gzip_l6` selection (controls short-document bias) |
| `gzip_level0_control` | ZIP-FIT score with `gzip` level 0 (store-only → pure length score) |
| `bm25` | BM25Okapi, one query per A target, per-query max-normalised, averaged |
| `char_ngram_tfidf` | char_wb 3–5-gram TF-IDF, mean cosine to A targets |
| `embedding_knn` | `all-MiniLM-L6-v2`, mean of the 10 nearest A-target cosines |
| `dsir` | hashed word uni+bi-gram (10k buckets) importance weights log p_A/q_pool, Gumbel top-k resampling |
| `zipfit_gzip_l6` | **primary**: mean over A of 1 − NCD(x, t), NCD = (C(x+t) − min(Cx,Ct))/max(Cx,Ct), gzip level 6 |
| `zipfit_lz4_l0` | same with LZ4 frame level 0 (paper's headline variant) |
| `zipfit_sym_gzip_l6` | symmetrised 0.5·(NCD(x,t)+NCD(t,x)), header-subtracted sizes, score residualised on log(token length) |
| `base` | no fine-tuning (reference) |

Saved per selection: ids, #docs, tokens, length stats, source mix, wall/CPU time; plus hardware metadata, score-vs-length Spearman, top-20 previews, and pairwise Jaccard.

## 4. Training, evaluation, statistics

- **Model:** `Qwen/Qwen2.5-1.5B` (base; general model so code fine-tuning has headroom). LoRA r=64, α=128, dropout 0.05, all attention+MLP projections; AdamW lr 2e-4, 5% warmup + cosine; seq 1,024 packed with EOS; batch 8 × grad-accum 2 → **122 steps = 1,998,848 tokens for every method** (matched steps and tokens).
- **Seeds:** 42, 43, 44 (training seed = selection seed for stochastic selectors). 11 methods × 3 seeds = 33 runs.
- **Eval (HumanEval-B only, 82 problems):** n=20 samples at T=0.8, top-p 0.95, max 384 new tokens, standard stop sequences; unbiased Pass@1 and Pass@10; greedy Pass@1; token-level CE of the canonical solution given the prompt (diagnostic only). Execution in a subprocess with a 10 s timeout.
- **Primary metric:** Pass@1 (n=20 unbiased), averaged over the 3 seeds per problem.
- **Statistics:** paired bootstrap over the 82 problems (10,000 resamples) for Δ = method − `zipfit_gzip_l6` and method − `random`; Holm correction over the primary-vs-others Pass@1 family.
- **Decision rule:** H* **SUPPORTED** iff `zipfit_gzip_l6` beats **both** `length_matched_random` and `bm25` on Pass@1 with 95% CIs excluding 0. If either CI includes 0 → **NOT SUPPORTED**; if either control is better with CI excluding 0 → **REFUTED** for that control. Secondary (reported, not gating): Pass@10, greedy, CE, `zipfit_sym_gzip_l6` and `zipfit_lz4_l0` vs the same controls, and `gzip_level0_control` vs `length_matched_random` (expected ≈ equal if level 0 is a pure length filter).

## 5. What we do with each outcome

- SUPPORTED → promote to main paper Table 1; add Phase 2 (second model, MBPP+, Lean-4 AF).
- NOT SUPPORTED / REFUTED → reframe the TMLR revision as "compression similarity ≈ cheap lexical/length filter: when it helps and when it does not", reporting these numbers as the headline negative result. No post-hoc metric switching.

## 6. Deviations

Any deviation (e.g. GPU type, OOM-driven batch change, a crashed seed) is logged in `results.md` under "Deviations" with the reason; the decision rule above is not changed.
