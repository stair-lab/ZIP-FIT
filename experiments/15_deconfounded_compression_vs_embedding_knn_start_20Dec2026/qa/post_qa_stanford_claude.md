ain 7.00%, so the +3.10pp splits into +1.25pp from length and +1.85pp from content.
   - The two length-matched primary contrasts agree. zstd_dict_gain − LMR is +1.85pp [+0.88, +3.00] and zstd_dict_lenstrat − random is +1.92pp [+0.96, +3.15]. Both have Holm p<0.0001 and 3/3 seeds, and compile@1 backs them (+4.65pp and +6.27pp).
   - zstd_dict_gain − zstd_dict_lenstrat has Holm p=0.0608 on faithful@1. It does not clear the primary metric and clears only on compile@1 (Holm p=0.0028).
   - Gzip normalized compression distance (NCD) at matched length is weak. ncd_top_lenstrat scores 5.13% against 3.90% for random (+1.23pp, untested), while ncd_bottom_lenstrat collapses to 1.29%. NCD is better at removing junk than at picking the best data. The accurate claim is "a trained zstd dictionary carries about 1.8pp of content signal beyond length", not "ZIP-FIT's gzip NCD does".

3. **H15b (zstd dictionary vs gzip): not supported on accuracy, supported on cost.** zstd_dict_gain − zipfit_gzip_l6 is +0.56pp [−0.26, +1.42], p=0.182, and not Holm-significant. The 3/3 seed sign agreement is not inference, because under a null it happens with probability 1/8 per direction. The real win is 0.98s against 40.6s of CPU, about 41×, at statistically indistinguishable quality. Write that as "no worse, much cheaper", with no equivalence claim, since you declared no equivalence margin.

4. **H15c (embedding_knn vs compression): not supported, and the reverse is not established either.**
   - embedding_knn − zipfit_gzip_l6 is −0.81pp [−2.06, +0.29] on faithful@1 (Holm p=0.16, 0/3 seeds, futility flagged). That is a null with a CI wide enough to hide ±2pp.
   - On compile@1 it is −3.25pp (Holm p=0.0004), which is a real loss.
   - embedding_knn − random is +1.74pp (Holm p=0.0072), with length nearly orthogonal (rho_len=−0.082). That makes it the cleanest independent evidence that content similarity helps.
   - Say "embedding is no better than compression and worse on compile@1". Do not say "compression beats embedding" on faithful@1.

5. **Judge unparsed rate (3.87% against the 2.0% gate from Exp 13) is a pre-registered gate breach.** Report it as a protocol deviation. The rate also differs by arm, and that matters for the direction of bias:
   - If unparsed counts as unfaithful, zstd_dict_gain (3.81%) is penalised against LMR (2.31%), which is conservative for contrast 1.
   - embedding_knn (3.04%) is penalised less than random (4.07%), so contrast 3 may be slightly inflated.
   - Needed fix: re-judge the 226 unparsed items (retry or a larger token budget) and rerun the primary contrasts. Failing that, show best-case and worst-case bounds.
   - Also note the judge's gold set (the 98.4% agreement) and the 0.79% corrupt rate (1/126) rest on a small n.

6. **LMR matched to zipfit (104 tokens) while zstd_dict_gain sits at 100 tokens is minor but should be closed.** From the length gradient (about 1.25pp over a 63-token median shift, roughly 0.02pp per token, assuming linearity), 4 tokens is about 0.1pp against a 1.85pp effect. The risk is in the shape of the length distribution, not the median. Report the KS statistic (Kolmogorov–Smirnov distance) between zstd_dict_gain and LMR, or add a length covariate or a LMR re-matched to the zstd_dict_gain histogram.

7. **The cost framing (110M-parameter GPU embedder at 155.7s against 52KB CPU zstd at 0.98s) is not apples to apples.** The 160× gap mixes hardware, implementation and amortisation. Report FLOPs or energy and the asymptotics in pool size (gzip NCD scales as pool × reference set), and note that the embedder is reusable. Even so, zstd dominates embedding_knn on compile@1 and is cheaper, so the efficiency conclusion survives.

8. **Scope limits.**
   - Only one model (Qwen2.5-7B), one domain (Lean 4 ProofNet) and 186 problems. The differences are 1–2pp, which is a handful of problems; the W/L/T counts show only 49 discordant problems for contrast 1.
   - The "3 seeds" capture training and sampling noise only, not variance from the choice of data pool.
   - Every fine-tuned arm beats base (0.13%) by 4–7pp, so selection is a second-order effect next to fine-tuning itself.
   - There is no multi-model or second-domain replication.

9. **Publishability across Exp 11-15.** I have only Exp 13 and 15 in front of me, so treat this as provisional.
   - **arXiv / Stanford Digital Repository (SDR): GO now.** It is a good fit for a deconfounded negative-plus-positive report: length is a confound, zstd dictionary and embedding both show content signal, and the original gzip NCD claim shrinks.
   - **TMLR (Transactions on Machine Learning Research): GO WITH CAVEATS.** Its bar is correctness and claims supported by evidence, not novelty, so it is reachable once the unparsed sensitivity analysis is done and the claims are scoped to the evidence.
   - **DMLR (Journal of Data-centric Machine Learning Research): plausible only if framed as a protocol and benchmark contribution.** That means the contamination-checked frozen split, length-confound controls and released selection code. It is weak as a method paper.
   - **NeurIPS main track: no.**

10. **Next steps, graded:**
    - [p 9/10] Re-judge the unparsed items and rerun the primary contrasts.
    - [p 8/10] Add the KS statistic and a length covariate for gain versus LMR.
    - [p 7/10] Test ncd_top_lenstrat, zstd_dict_lenstrat and embedding_knn against random as exploratory contrasts, and add a margin-based equivalence test for H15b/H15c.
    - [p 6/10] Report cost on equal footing (FLOPs or energy).
    - [p 5/10] Replicate on one more model or domain to move toward TMLR.

**TLDR-end:** [ZIP-FIT Exp 15: Reviewer-2 post-QA audit] GO WITH CAVEATS. H15a is supported only for the zstd dictionary. H15b is a null on accuracy and a win on cost. H15c shows embedding is no better than compression and worse on compile@1. Fix the unparsed-rate breach first. Release to arXiv/SDR now, then TMLR after the fixes. DMLR only with protocol framing.
