# ZIP-FIT publishability verdict (arXiv, Stanford SDR/SearchWorks, TMLR/DMLR)

**As of 12-13-2026 23:30 PST.** Draft written while Exp 13 runs; the Exp 13 lines get filled in when its preregistered verdict lands (see `STATUS.md`). Nothing has been submitted or deposited.

## 1. Main hypothesis, honest status
*ZIP-FIT's gzip-NCD selection beats strong controls, especially length-matched random, because it captures target-aligned structure, not just length.*

| Evidence | Result | Reading |
|---|---|---|
| Exp 11, code (HumanEval disjoint 82/82, Qwen2.5-1.5B, 10 selectors × 3 seeds) | ZIP-FIT − length-matched random **−1.00 pp [−2.44, +0.43]**; ZIP-FIT − BM25 **+5.39 [+3.64, +7.24]**; gzip-0 (length only) **beat** ZIP-FIT by +2.42 pp (Holm p 0.0036) | NOT SUPPORTED; length explains the gain |
| Exp 12, Lean 4 autoformalization (Qwen2.5-1.5B, ProofNet#-test 186, faithful@1) | − LMR **+0.59 [−0.25, +1.65]**; − gzip-0 **+0.25 [−0.34, +0.97]**; − BM25 **+1.74 [+0.54, +3.21]** | NOT SUPPORTED, underpowered (base rate ~2–3%) |
| Exp 13, Lean 4, Qwen2.5-7B, n=16, autoImplicit off, non-superiority margin 1.5 pp + within-length top/bottom-NCD arms | **PENDING** (ETA ~06:00 PST 12-14) | decides H13a (vs length controls) and H13b (structure within length) |
| Exp 14, HumanEval 164-vs-82 target/eval leakage audit (CPU, done) | target = eval vs disjoint: ZIP-FIT score Spearman **0.9999**, selection Jaccard 0.99; ZIP-FIT vs gzip-0 Jaccard **0.92**; ZIP-FIT has 2x random's rate of eval-13-gram-overlapping docs (4.9% vs 2.4%) but the within-source rate is the same (5.0% vs 4.9-5.7%) | on code ZIP-FIT is a target-insensitive length filter; legacy undecontaminated numbers carry a contamination confound |

**Verdict today: the "because it captures structure, not just length" clause is not supported in either domain tested, and in code it is contradicted (a pure length filter does better).** Unless Exp 13 shows a significant, seed-consistent within-length top − bottom gap AND a win over both length controls, the paper cannot claim the mechanism.

## 2. Venue verdicts
- **arXiv: YES, publishable** as a v2 replacement of arXiv 2410.18194 (or a new companion note) with the reframed claim below. arXiv has no novelty bar; a careful negative/clarifying result with preregistration is a legitimate preprint. Blockers are administrative, not scientific: all 7 authors must agree to the new framing and to being listed, and the leaked HF token must be revoked first.
- **Stanford SDR / SearchWorks: YES** once arXiv-ready. SDR accepts a PDF + code/data snapshot from a Stanford affiliate (Brando deposits; license e.g. CC-BY 4.0); it gets a PURL/DOI and appears in SearchWorks. Same author-consent requirement. No peer review, so the reframed version is fine.
- **TMLR (Paper 10742, major revision): POSSIBLE, only with the reframe.** TMLR judges whether claims are supported, not significance. The AE's core complaint (length confound, leakage, missing baselines) is now answered with preregistered evidence — but the answer is that the original mechanism claim is wrong. A revision that states this plainly, keeps the useful positive (cheap target-aware filter beats BM25/random in two domains), and reports length controls as first-class results is acceptable-in-principle. Submitting the original framing would be rejected.
- **DMLR (v2 submission prepared, not submitted): POSSIBLE, same reframe.** DMLR values data-centric negative results and audits. Still waits on Brando's Funding text, competing interests, 7-author consent, OpenReview sign-in, explicit Submit approval. Recommend not submitting to both TMLR and DMLR simultaneously (dual-submission policy) — pick one.

## 3. Reframed paper outline
**Working title:** "Compression Similarity for Data Selection Is Mostly a Length Filter: A Preregistered Re-examination of ZIP-FIT"
1. Intro: compression-based selection is attractive (no embeddings, CPU-only); question whether its gains come from target alignment or from document length.
2. Method recap: NCD, why gzip similarity is length-biased (Spearman −0.82 with length in the Lean pool); gzip-0 store-only as a pure length probe.
3. Protocol: disjoint target/eval splits (HumanEval 82/82, ProofNet# valid/test), 13-gram decontamination, matched token budgets, length-matched random, gzip-0, BM25, DSIR, (embedding kNN in code), paired problem bootstrap + Holm, preregistration.
4. Results, code (Exp 11): ZIP-FIT ≫ BM25, ≈ length-matched random, < gzip-0.
5. Results, Lean (Exp 12 + Exp 13): power, compile vs faithful, autoImplicit control, within-length top vs bottom NCD.
6. Leakage audit (Exp 14): why the original 164-on-164 HumanEval numbers overstate the effect.
7. Discussion: when compression similarity can still help (cheap target-aware pre-filter; removing off-domain junk / bad tail), recommendations (always report length-matched and length-only controls).
8. Limitations: small models (1.5B/7B), LoRA budgets of 2M tokens, one judge model, two domains.

## 4. Checklist of what's left
- [ ] Exp 13 finishes; preregistered verdict, independent recompute, frontier review (D2) → fill section 1.
- [ ] Exp 14 results.md committed (in progress).
- [ ] **Revoke the Hugging Face token that leaked in git history** (`experiments/rebuttals/zipfit/ft_and_eval.py`, commits from 2024-11-29/30). Revoking at huggingface.co/settings/tokens is the fix; history rewrite optional. Needs Brando (his HF account).
- [ ] **Consent of all 7 authors** to the reframed claim and author list (arXiv v2, SDR, TMLR/DMLR). Needs Brando to email them.
- [ ] Rewrite abstract/intro/conclusion around the length finding; move original 164-on-164 numbers to an appendix with the leakage caveat.
- [ ] Human or second-family audit of 50–100 judge verdicts (mega-QA D1 deferred item).
- [ ] Optional strengtheners: embedding-kNN and D4 at matched budget on the Lean pool; a third domain.
- [ ] Choose ONE of TMLR revision or DMLR; Brando approves the final PDF and clicks Submit himself.
- [ ] SDR deposit form (license, abstract, files) — Brando's Stanford login.

---

## Final Update (2026-12-21, Post-Exp 13 Completion & 2-Account Reviewer-2 Post-QA)

- **Exp 13 (`Qwen2.5-7B`, Lean 4 ProofNet#-test `n=186`, 3 seeds, `autoImplicit false`, `Qwen3.6-27B` judge — commit `3ed8318`):**
  - Independent QA recompute (`qa/qa_recompute.json`) matched `aggregate13.py` to `1e-6` on all methods and contrasts.
  - **Strict PREREG verdict:** Did not pass the strict preregistered bar due to (1) judge unparsed rate `244/6,853 = 3.56%` exceeding the `2.0%` gate (all other controls passed: Lean positive `177/186 = 95.2%`, Lean negative `0/5`, judge gold `98.4%`, mismatch `0.0%`, corrupt `0.79%`) and (2) point estimates `+1.29 pp` vs LMR and `+1.21 pp` vs `gzip_level0_control` falling slightly below the `+1.5 pp` minimum.
  - **Narrowed scientific conclusion (vetted by `vals-codex` + `vals-claude`, both GO WITH CAVEATS):**
    - `zipfit_gzip_l6` (`6.44%` faithful@1, `19.47%` compile@1) beat `length_matched_random` (`5.15%`, `16.52%`) by **+1.29 pp** `[+0.32, +2.37]` (Holm `p = 0.0066`, 3/3 seeds; compile@1 **+2.95 pp**, `p < 0.0001`) and `gzip_level0_control` (`5.23%`, `17.24%`) by **+1.21 pp** `[+0.44, +2.05]` (Holm `p = 0.0024`, 3/3 seeds; compile@1 **+2.23 pp**, `p < 0.0001`).
    - Within tightly matched length bins (KS = 0.005), `ncd_top_lenstrat` (`5.13%` f@1, `18.25%` c@1) beat `ncd_bottom_lenstrat` (`1.29%`, `5.76%`) by **+3.84 pp** `[+1.84, +6.22]` (`p < 0.0001`, 3/3 seeds; compile@1 **+12.49 pp**) and `random` (`3.90%`, `12.66%`) by **+1.23 pp** `[+0.25, +2.41]` (`p = 0.0084`, 3/3 seeds; compile@1 **+5.59 pp**).
    - Roughly half of ZIP-FIT's `+2.54 pp` gain over random (`6.44%` vs `3.90%`) is explained by length (`+1.25 pp` for random -> LMR) and roughly half (`+1.21` to `+1.29 pp`) remains after length matching.
- **Updated Venue Verdict (2-account Reviewer-2 consensus):**
  - **arXiv & Stanford Digital Repository (SDR): GO NOW** with the preregistration deviation table (disclosing the `3.56%` unparsed judge rate and `< 1.5 pp` point estimate) and narrowed claims.
  - **TMLR: Plausible after targeted revision** — requires blinded adjudication of the 244 unparsed judge cases, adding Exp 15's dense `embedding_knn` & `zstd_dict` baselines (currently running on `skampere3`), and scoping claims honestly.
  - **DMLR: Weak** unless paired with a released data artifact and a second clean benchmark.

---

## Final Series Synthesis (Exp 11–15, Updated 2026-12-21 Post-Exp 15 Completion & 2-Account Post-QA)

- **What Exp 11–15 collectively establish:**
  - **Exp 11 & 12 (1.5B scale / Phase 1):** Uncovered the severe length confound in raw gzip-6 ZIP-FIT (`rho_len = -0.82`, OLS `R^2 = 0.726`) and showed that at 1.5B scale (`~2%` faithful@1 floor) ZIP-FIT was indistinguishable from length controls.
  - **Exp 14 (HumanEval leakage audit):** Showed legacy HumanEval numbers carried a source-mix contamination confound (97% Alpaca; 4.9% vs 2.4% 13-gram overlap).
  - **Exp 13 (7B Lean 4 ProofNet#, `3ed8318`):** On a clean, zero-contamination benchmark (`0/114,656` 13-gram overlap), roughly half of raw ZIP-FIT's `+2.54 pp` gain over random (`6.44%` vs `3.90%`) is explained by length (`+1.25 pp` random -> LMR) and roughly half (`+1.21` to `+1.29 pp`, Holm `p <= 0.0066`, `compile@1` `+2.95 pp`) remains after length matching; within length bins (KS = `0.005`), NCD separates top from bottom by `+3.84 pp` (`+12.49 pp` `compile@1`).
  - **Exp 15 (7B Lean 4 ProofNet#, deconfounded compression vs Zstd dict vs BGE Embedding-kNN):**
    - A 52 KB **`zstd --train` target dictionary** (`zstd_dict_gain`, `0.98 s` CPU) ranked #1 overall (`7.00%` `faithful@1`, `21.17%` `compile@1`), beating LMR by **`+1.85 pp`** (Holm `p < 0.0001`, 3/3 seeds, survives adversarial unparsed bounds `+1.47 pp` `[+0.53, +2.58]`).
    - **Length-stratified Zstd dictionary (`zstd_dict_lenstrat`, KS = `0.012` vs random)** beat `random` by **`+1.92 pp`** `[+0.96, +3.15]` (Holm `p < 0.0001`, `compile@1` `+6.27 pp`, survives adversarial unparsed bounds `+1.40 pp` `[+0.41, +2.65]`) — proving genuine beyond-length target-compression signal.
    - **Dense `embedding_knn` (`BAAI/bge-base-en-v1.5`, Gap c, `155.7 s` GPU)** beat `random` (`+1.74 pp`, Holm `p = 0.0072`) but was **no better than compression** (`-0.81 pp` vs `zipfit_gzip_l6`, Holm `p = 0.16`; **`-3.25 pp`** worse on deterministic `compile@1`, Holm `p = 0.0004`; `-1.37 pp` exploratory vs `zstd_dict_gain`).
- **Final Venue Verdict (2-account Reviewer-2 consensus: `stanford-claude` + `vals-codex`, both GO WITH CAVEATS):**
  - **arXiv & Stanford Digital Repository (SDR): GO NOW** with the honest length-confound + Zstd-dict + BGE-kNN narrative and explicit disclosure of the `3.56%` (Exp 13) / `3.87%` (Exp 15) unparsed judge gate breach.
  - **TMLR: GO WITH CAVEATS / CONDITIONAL** — reachable once the 226–244 unparsed judge items are re-judged (higher token budget) and claims are strictly scoped to the verified Lean 4 7B evidence (optional: add a second model/domain for extra strength).
  - **DMLR: Conditional on protocol/artifact framing** (frozen contamination-checked split, length-confound controls, and released selection code; weak as a pure method paper).
  - **NeurIPS main track: No** (single model, single domain, `n = 186`).
