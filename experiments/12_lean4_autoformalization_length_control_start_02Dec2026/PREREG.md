# Exp 12 preregistration: does ZIP-FIT beat a length-matched control on Lean 4 autoformalization?

Date: 12-02-2026 (written before any Exp 12 selection, training or evaluation ran)

**Owner:** Grok Bot (zipfit), for Brando Miranda. **Host:** SNAP `skampere3` (idle B200 GPUs 0, 1, 6 only; CPU for Lean). **Cost:** open weights only, $0.

## 1. Why this experiment

Exp 11 (preregistered, Python/HumanEval-B) found **H\* NOT SUPPORTED**. ZIP-FIT gzip-6 scored −1.00 pp Pass@1 versus length-matched random (95% CI [−2.44, +0.43]). A pure-length gzip-0 control beat ZIP-FIT by +2.42 pp. The paper's second headline domain, autoformalization (AF), has never been evaluated on a downstream metric. TMLR #10742 reviewers and the AE asked for Lean 4 compile results and length/random controls. Three frontier models chose this experiment independently (3/3; see `DECISIONS.md` D1). All three said compile-with-`sorry` alone can be gamed by short or trivial statements, so a semantic-fidelity check is the primary metric.

## 2. Hypothesis

**H_AF:** At a matched 2M-token budget on a Lean-only NL→FL pool, fine-tuning on ZIP-FIT gzip-6 selections (target = ProofNet#-valid) yields a higher **faithful@1** on ProofNet#-test than fine-tuning on **length-matched random** and on **BM25** selections.

## 3. Data (frozen by `select_af.py`)

- **Target (selection only):** `PAug/ProofNetSharp` valid, 185 problems. **Eval:** ProofNet# test, 186 problems. The ID sets are disjoint (asserted). Hashes go in `splits/proofnet_split.json`.
- **Pool (Lean only, no web text):** all of `internlm/Lean-Workbook` (NL + formal statement pairs) plus a seeded random sample (`random.Random(0)`) of 120,000 from `FrenzyMath/Herald_statements`. Each doc is formatted as `Natural language statement:\n<nl>\nLean 4 formal statement:\n<theorem ... :=> by sorry\n`. Import, open and set_option lines are stripped. Docs are truncated to 4,096 characters.
- **Decontamination:** exact-duplicate removal (whitespace-normalized SHA-256). Any doc sharing a word 13-gram with any ProofNet# valid or test NL statement or formal statement is dropped (same rule as Exp 11).

## 4. Methods (selectors imported unchanged from Exp 11 `select_and_diagnose.py`)

`zipfit_gzip_l6` (primary), `length_matched_random` (20 length bins matched to the ZIP-FIT selection, seeds 42/43/44), `gzip_level0_control`, `bm25`, `dsir` (hashed uni+bigram importance weights + Gumbel top-k, seeds 42/43/44), `random` (seeds 42/43/44), plus `base` (no fine-tuning). Budget: 2,000,000 tokens of Qwen2.5 tokens, filled greedily in score order.

## 5. Training, evaluation, statistics

- **Model:** `Qwen/Qwen2.5-1.5B`. Trainer imported unchanged from Exp 11: LoRA r=64, α=128, all attention+MLP projections, AdamW lr 2e-4, 5% warmup + cosine, seq 1,024 packed, batch 8 × grad-accum 2, **122 steps = 1,998,848 tokens** for every fine-tuned cell. Seeds 42/43/44 (7 methods × 3 = 21 cells).
- **Generation (vLLM):** prompt `Natural language statement:\n<nl>\nLean 4 formal statement:\n`. Greedy plus n=10 samples at T=0.8, top-p 0.95, 256 max tokens, stop at a blank line or the next `Natural language statement:`. The statement is cut at the `:=` that starts the proof, and `:= by sorry` is appended. Statements not starting with `theorem`/`lemma`, or containing `sorry`/`axiom`/`admit`/`import`/`native_decide`, count as failures.
- **Compile:** each `<ProofNet# header> + candidate` is compiled with Lean v4.18.0 + Mathlib (`/dfs/scratch0/brando9/mathlib4`, commit aa936c36e84) via `lake env lean`, 120 s timeout. Success = exit 0 and no `error` message. Controls: all 186 gold test statements (reported as the achievable ceiling on this Mathlib) and 5 broken statements (must all fail).
- **Fidelity judge (blinded):** `Qwen/Qwen3.6-27B` (local open weights, vLLM, greedy, thinking off) judges every unique compiled (problem, statement) pair. It sees only the NL statement, the gold formalization and the candidate, in seeded random order, with no method or seed labels, and outputs FAITHFUL/UNFAITHFUL. Controls: gold vs gold (expect ≈100% FAITHFUL) and NL vs another problem's gold (expect ≈0% FAITHFUL). If the mismatch control exceeds 10% FAITHFUL or the gold control falls below 90%, faithful@k is labelled unreliable and the decision falls back to compile@1, recorded as a deviation.
- **Metrics:** **primary faithful@1** = mean over problems of (#samples that compile AND are judged faithful)/10, seed-averaged per problem. Secondary: compile@1, faithful@10 and compile@10 (any of 10), greedy compile/faithful, shape-ok rate, median statement length (chars), and CE of the gold statement (diagnostic; the paper's original metric).
- **Statistics:** paired bootstrap over the 186 problems (10,000 resamples) of method − `zipfit_gzip_l6` and method − `random`. Holm correction over the primary-vs-others faithful@1 family.

## 6. Decision rule

**H_AF SUPPORTED** iff `zipfit_gzip_l6` beats **both** `length_matched_random` and `bm25` on faithful@1 with 95% CIs excluding 0. If either CI includes 0 → **NOT SUPPORTED**. If either control is better with its CI excluding 0 → **REFUTED** for that control. Not gating but reported: the same contrasts on compile@1, ZIP-FIT vs `gzip_level0_control` (does compression add anything beyond length?) and vs `random`.

## 7. What each outcome means for the paper

- SUPPORTED: AF is a domain where compression similarity carries signal beyond length. The paper becomes "length explains ZIP-FIT on code but not on formal math".
- NOT SUPPORTED / REFUTED: together with Exp 11 this is the headline diagnostic result. ZIP-FIT's reported gains are not distinguishable from length selection in either domain. No post-hoc metric switching.

## 8. Known limitations (stated up front)

Single model size (1.5B). The compile-with-`sorry` metric checks elaboration only. The LLM judge is an open-weight proxy with no human validation tonight. The Mathlib version may not compile every gold ProofNet# statement (the ceiling is reported). ProofNet# is small (186), so CIs will be wide.

## 9. Deviations

- 12-02-2026 ~22:00 PST, before any cell produced results: an environment-only fix. The first smoke cell failed in cuDNN SDPA because the login `LD_LIBRARY_PATH` points at CUDA 12.4. vLLM's FlashInfer JIT failed with the CUDA 12.4 nvcc on B200. `run_all.sh` now unsets `LD_LIBRARY_PATH`, uses CUDA 12.8 nvcc and sets `VLLM_USE_FLASHINFER_SAMPLER=0` (sampling falls back to vLLM's PyTorch sampler). No protocol, data, metric or decision-rule change. In the same pre-results window, the judge's `max_tokens` went from 256 to 512 after a smoke test showed REASON lines long enough to risk truncating the VERDICT. Unparsed replies still count as UNFAITHFUL and are reported. One smoke cell (`zipfit_gzip_l6` seed 42) ran with the final code and environment. Its outputs are kept as the real cell. They were checked only for format (99.9% shape-ok), not for scores.
- 12-03-2026 01:09 PST, judge attempt 1 failed before producing any verdicts. Another user's job took GPU 0 between the free-check and vLLM start, causing an OOM during memory profiling (log: `results/logs/judge_attempt1_failed.log`). At 02:44 PST the same `judge.py` (same model, prompt, `max_tokens` 512 and caches) was rerun on idle GPU 6 before any faithful results existed. Aggregation and QA were rerun after it. No protocol change.
- 12-03-2026, post hoc, a negative-control design flaw: §5 required all 5 broken statements to fail. `neg3` (`∀ n : NoSuchType, n = n`) compiles because Lean's default `autoImplicit` binds the unknown identifier as an implicit type variable. The checker is behaving correctly; the control was badly written. The other 4/5 fail as intended and the positive control is 180/186. The preregistered compile results are kept as is, with the disclosure that compile@k gives credit to statements with auto-bound unknown identifiers. A post-hoc `autoImplicit false` sensitivity analysis (results.md) shows this affects methods unequally (19% of ZIP-FIT's compiled samples vs 30% of LMR's). The faithful@1 verdict is unchanged. faithful@1, the gating metric, is much less exposed: a candidate counts only if the blinded judge also rates it a faithful formalization, and a statement over an auto-bound junk type would normally be rated UNFAITHFUL. Decided by frontier consensus in DECISIONS D2.
