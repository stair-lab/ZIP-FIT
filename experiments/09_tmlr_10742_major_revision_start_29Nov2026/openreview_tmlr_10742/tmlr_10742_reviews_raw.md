# OpenReview Record: TMLR Submission #10742 (`R6xyADAmh5`) (11-29-2026)

**Doc link:** <https://github.com/stair-lab/ZIP-FIT/blob/main/experiments/09_tmlr_10742_major_revision_start_29Nov2026/openreview_tmlr_10742/tmlr_10742_reviews_raw.md>

- **Date:** 11-29-2026
- **As of:** 11-29-2026
- **OpenReview Forum:** <https://openreview.net/forum?id=R6xyADAmh5>
- **Revisions URL:** <https://openreview.net/revisions?id=R6xyADAmh5>
- **Title:** ZIP-FIT: Embedding-Free Data Selection via Compression-Based Alignment
- **Authors:** Elyas Obbad (`~Elyas_Obbad1`), Brando Miranda (`~Brando_Miranda1`), Iddah Mlauzi (`~Iddah_Mlauzi1`), Rylan Schaeffer (`~Rylan_Schaeffer2`), Kamal Obbad (`~Kamal_Obbad1`), Suhana Bedi (`~Suhana_Bedi1`), Sanmi Koyejo (`~Sanmi_Koyejo1`)
- **Submitted / Modified Dates:** `07-22-2026` (`22 Jul 2026`, modified `10-13-2026` / `13 Oct 2026`)
- **Submission Type:** Regular submission (no more than 12 pages of main content)
- **Competing Interests:** `N/A`
- **Human Subjects Reporting:** `N/A`
- **License:** CC BY 4.0
- **Assigned Action Editor:** Yen-Chang Hsu (`qYmT`, `~Yen-Chang_Hsu1`)
- **Decision:** **Reject** (`Resubmission Of Major Revision: The authors may consider submitting a major revision at a later time.`)
- **Author Rebuttal / Discussion Replies Posted:** **0** (no author response was posted during the `09-02-2026` to `10-10-2026` discussion period)

**TLDR:** Verbatim OpenReview archive for Transactions on Machine Learning Research (TMLR) submission `#10742` (`R6xyADAmh5`, *"ZIP-FIT: Embedding-Free Data Selection via Compression-Based Alignment"*), preserving the submitted abstract, Action Editor (AE) `qYmT`'s review approval and decision, and all three reviews (`6hRP`, `gHwi`, `Rh92`).

> [!NOTE]
> The blocks below preserve the exact text pasted by Brando Miranda from the OpenReview console on `11-29-2026` (`5 / 5 replies shown`), including original typo formatting inside reviewer blocks (for example, `Weaknessess`, `trengths`, `Strenghten`), with only a single space inserted immediately after five OpenReview HTML field-label colons (`Summary Of Contributions:`, `Explain your answer above:`, `Requested Changes:`, `Broader Impact Concerns:`, `Additional Comments:`).

---

## Abstract (Submitted)

```text
Data selection is crucial for optimizing language model (LM) performance on specific tasks, yet most existing methods fail to effectively consider the target task distribution. Current approaches either ignore task-specific requirements entirely or rely on approximations that fail to capture the nuanced patterns needed for tasks like Autoformalization or code generation. Methods that do consider the target distribution often rely on simplistic, sometimes noisy, representations, like hashed n-gram features, which can lead to collisions and introduce noise. We introduce ZIP-FIT, a data selection framework that uses gzip compression to directly measure alignment between potential training data and the target task distribution. Our key insight is that compression-based similarity captures both syntactic and structural patterns relevant to the target task, enabling more precise selection of truly task-relevant data. In extensive evaluations on Autoformalization and Python code generation, ZIP-FIT significantly outperforms leading baselines like DSIR and D4. Models trained on ZIP-FIT-selected data achieve their lowest cross-entropy loss up to 85.1% faster than baselines, demonstrating that better task alignment leads to more efficient learning. In addition, ZIP-FIT performs selection up to 65.8% faster than DSIR and two orders of magnitude faster than D4. Notably, ZIP-FIT shows that smaller, well-aligned datasets often outperform larger but less targeted ones, demonstrating that a small amount of higher quality data is superior to a large amount of lower quality data. Our results imply that task-aware data selection is crucial for efficient domain adaptation, and that compression offers a principled way to measure task alignment. By showing that targeted data selection can dramatically improve task-specific performance, our work provides new insights into the relationship between data quality, task alignment, and model learning efficiency.
```

---

## 1. Decision by Action Editor `qYmT` (Yen-Chang Hsu)

- **Posted / Modified:** `10 Oct 2026, 23:51` (modified: `13 Oct 2026, 12:15`)
- **Visibility:** `Everyone`
- **Revisions URL:** <https://openreview.net/revisions?id=LQcn9u23SR>

```text
Are the claims made in the submission supported by accurate, convincing and clear evidence?: No
Explain your answer above: Two of the three reviewers (6hRP, gHwi) judged that the evidence does not support the claims, and AE agrees with the concerns raised by the reviewers. The authors did not respond to the reviews. These unresolved concerns lead to a clear rejection.
Would at least some individuals in TMLR's audience be interested in knowing the findings of this paper?: Yes
Explain your answer above: All reviewers agree that a cheap, embedding-free, target-aware selection method is of interest.
Recommendation: Reject
Resubmission Of Major Revision: The authors may consider submitting a major revision at a later time.
Additional Comments: Two of three final recommendations are Leaning Reject (6hRP, gHwi), and both said claims and evidence are not aligned. The authors posted no response during discussion.
The main gaps are:
Task performance is claimed but not measured. Improved task performance is inferred mostly from target cross-entropy. The autoformalization experiments report no parse, compile or correctness metric. The only task-level result is HumanEval, and it appears only in the appendix.
Possible test-set leakage on HumanEval. It is unclear whether the HumanEval problems used for selection are excluded from the reported Pass@k.
The score and baselines are not well justified. The alignment score is not motivated. Simple baselines are missing, including random selection (also requested by Rh92) and lexical or retrieval methods. The candidate pools mix related data with clearly off-domain text, so it is unclear what signal the method captures.
```

---

## 2. Review of Paper10742 by Reviewer `6hRP`

- **Posted / Modified:** `02 Sept 2026, 22:15` (modified: `02 Sept 2026, 22:15`)
- **Visibility:** `Everyone`
- **Revisions URL:** <https://openreview.net/revisions?id=Ix1yCA0Dn8>
- **Note from AE Decision:** AE `qYmT` reports that `6hRP`'s final recommendation at decision time was `Leaning Reject` and that both `6hRP` and `gHwi` ultimately judged that claims and evidence were not aligned after no author response was posted.

```text
Summary Of Contributions: Contributions:
The authors propose an alignment metric for selection of training data.
The metric is based on a common compression algorithm.
The paper demonstrates the utility of the metric on finetuning AutoFormalization and Code generation models by comparing with two additional methods D4 and DSIR.
Weaknessess: W1. There is no motivation, nor reference provided for defining the normalized compression distance. It is introduced as Step 4 within Algorithm 1. More detailed discussion/explanation is needed, why the metric is defined as it is. W2. Algorithm 1 disregards possible overlaps in data among candidate datasets. If several of them were very similar with high alignment score, it would prefer them to a more diverse dataset, albeit with worse alignment scores.
Are the claims made in the submission supported by accurate, convincing and clear evidence?: Yes
Explain your answer above: The authors provided finetuning experiments in AutoFormalization and Code generation. The method performed favorably when compared with other methods - D4 and DSIR.
Would at least some individuals in TMLR's audience be interested in knowing the findings of this paper?: Yes
Explain your answer above: Even though leading labs producing frontier models make use of all available data, finetuning of models for specialized domains will remain an important application of machine learning.
Requested Changes: Critical.
The authors should describe rationale behind the definition of alignment score.
There are multiple sections introducing Autoformalization (Section 2.1, which looks a bit odd too), and (Section 7, a bit too late, since Autoformalization results were already discussed). Also, Code generation which is the second test domain in the paper, is omitted from both. This should be harmonized.
Increase legibility of diagrams (too small font was used in some).
Strenghten the work.
I found discussion of naming ZIP-FIT a bit whimsical. It is not named ZIPF-IT, so why mention Zipf's law?
I do not understand why important section H about future work in Appendix is not included in the paper.
Broader Impact Concerns: I did not identify any issues with ethical implications of the work.
```

---

## 3. Review of Paper10742 by Reviewer `gHwi`

- **Posted / Modified:** `02 Sept 2026, 13:43` (modified: `02 Sept 2026, 22:15`)
- **Visibility:** `Everyone`
- **Revisions URL:** <https://openreview.net/revisions?id=yZQHnsrpWB>
- **Final Recommendation (per AE Decision):** `Leaning Reject`

```text
Summary Of Contributions: The paper proposes ZIP-FIT, a model-free data-selection method intended to identify source examples aligned with a target task. For each source example, ZIP-FIT computes gzip-based normalized compression distance against examples from a small target validation set, averages the resulting similarity scores, and selects the top-ranked examples for fine-tuning. The method is evaluated on autoformalization and Python code generation with several model families. Most experiments measure target-set cross-entropy as a function of training tokens; an appendix additionally reports HumanEval Pass@1/Pass@10 and selection time. The paper compares primarily with DSIR and D4, with a more limited comparison to LESS, and studies several compressors and compression levels.
trengths:
The method is simple, training-free, and does not require a pretrained embedding model. This could make it useful when compute, model access, or labeled target data are limited.
The paper studies multiple model types and two target domains, and it raises the useful practical question of whether a small aligned subset can outperform a larger weakly related dataset.
The HumanEval results suggest that compression-based selection may provide a real signal beyond random or generic curation, and the compressor ablation is informative.
The general goal—cheap, target-aware selection for fine-tuning—is relevant to the TMLR audience.
Weaknesses:
Most of the evidence measures cross-entropy rather than task success. In particular, the autoformalization experiments do not report Lean parsing, compilation, theorem-statement equivalence, or proof correctness. Lower token-level loss does not establish improved autoformalization. HumanEval is the only reported task-level evaluation and appears only in the appendix.
The paper reports no independent seeds, error bars, confidence intervals, or statistical tests, despite repeatedly using “significantly.” The robustness of small differences and the claimed convergence-speed improvements cannot be assessed.
There is a serious conceptual error in the interpretation of compression level. gzip/DEFLATE, zstd, LZ4, and Snappy are lossless compressors: increasing the compression level does not remove information from the decompressed data. Statements that aggressive compression “removes subtle information” and that LZ4/Snappy trade speed for “lossy compression” are incorrect. Compression level can change the code length and therefore the ranking heuristic, but not information preservation.
The method is insufficiently characterized. gzip/DEFLATE uses a finite sliding window; the result is sensitive to serialization, sequence length, concatenation order, headers, and compressor settings. The paper does not test symmetrizing the concatenation order, removing fixed overhead, controlling length, changing separators, or truncating examples. These choices may explain the score as much as the claimed long-range syntactic/structural alignment.
The HumanEval split is ambiguous and potentially leaking. The main text says HumanEval is used for validation with a separate held-out portion for final testing, while Appendix H describes 82 examples as “half the HumanEval test set.” Table 1 is labeled simply as HumanEval. It is not clear whether the reported Pass@1/Pass@10 is computed on a disjoint 82-example test half or on all 164 problems, including the selection set.
The baseline suite is not sufficiently diagnostic. D4 is primarily a deduplication/diversity method rather than a target-aware nearest-neighbor selector, and LESS appears only in one comparison. Simple lexical/BM25, character or token n-gram similarity, edit distance, pretrained embedding retrieval, target perplexity, and influence/gradient-based selection should be evaluated consistently on both tasks.
The source pools mix highly related data with trivially unrelated C4 and WikiText material. This makes coarse domain filtering easier and does not show that ZIP-FIT can select among difficult within-domain candidates. Some of the paper's own highly ranked qualitative code examples concern music, stock photos, or community theatre, which weakens the claim that the method selects “truly task-relevant” data.
The speed and reproducibility claims lack essential details: hardware, CPU parallelism, compressor version/level, byte encoding, separators, maximum example length, caching, target-set size scaling, and whether reported times include all pairwise compression. Code and exact selection indices are not provided.
Are the claims made in the submission supported by accurate, convincing and clear evidence?: No
Explain your answer above: The experiments provide preliminary evidence that the ZIP-FIT ranking correlates with lower target cross-entropy and may improve HumanEval performance in one setting. They do not support several broader claims in the current manuscript.
First, the claim of improved “task-specific performance” is based predominantly on cross-entropy. For autoformalization, no task-level correctness metric is reported, even though formal outputs can be mechanically parsed and checked. The paper therefore cannot conclude that ZIP-FIT improves autoformalization rather than only increasing token-level similarity to the target corpus.
Second, “significant” and exact speedup claims are presented without repetitions or uncertainty. A single fine-tuning trajectory per condition cannot establish robust superiority, especially when small datasets, stochastic optimization, and quantized LoRA are involved.
Third, the proposed explanation for the compressor-level ablation is technically incorrect. These compressors are lossless, so stronger compression does not discard recoverable content. The observation may still be real, but it requires an explanation based on how different code lengths change the NCD-like ranking, not on information removal.
Fourth, the section titled “Higher alignment interventionally achieves better model performance” does not establish an intervention on semantic alignment. Datasets are grouped or selected using ZIP-FIT itself and are heterogeneous in domain, so the observed association is confounded by dataset identity and lexical/domain proximity. This is not sufficient evidence for the claimed causal interpretation.
Finally, the possible HumanEval validation/test overlap must be resolved before the only task-correctness result can be interpreted.
Would at least some individuals in TMLR's audience be interested in knowing the findings of this paper?: Yes
Explain your answer above: Researchers working on data selection, efficient fine-tuning, compression-based similarity, and low-resource domain adaptation would likely be interested in the idea. The method is unusually simple, requires no learned representation, and can be implemented with standard compressors. A careful study could also be valuable even if compression similarity ultimately behaves mainly as a strong lexical or local-pattern baseline. The paper would be substantially more useful to this audience if it clearly characterized what signal the method captures, compared it with simple non-neural retrieval controls, and evaluated downstream correctness rather than mainly validation loss.
Requested Changes:
Establish downstream task correctness. For autoformalization, report at least parsing/compilation rate and an appropriate semantic or theorem-statement correctness measure on a held-out set. For code generation, report HumanEval results in the main paper and add another disjoint benchmark if feasible. Keep cross-entropy as a diagnostic rather than the principal task metric.
Resolve data-split ambiguity and rule out leakage. Specify every source, validation, and test example used for ranking, model selection, and final evaluation. Explicitly state whether the 82 HumanEval validation examples are excluded from all reported Pass@1/Pass@10 calculations. Release stable indices or hashes for all splits.
Add robust statistics and stronger baselines. Repeat selection/fine-tuning with multiple independent seeds and report confidence intervals or paired tests. Compare consistently against random selection, BM25/lexical n-grams, edit-distance or character-compression controls, embedding nearest-neighbor retrieval, DSIR, D4, LESS, and at least one target-aware perplexity/influence method under matched token and tuning budgets.
Correct and analyze the compression mechanism. Remove the claims that higher compression removes information or that LZ4/Snappy are lossy. Report sensitivity to compressor and level, x–y versus y–x concatenation, a symmetrized score, headers, separators, encoding, length normalization, and truncation. Discuss the finite gzip window and test performance as source/target examples exceed it. Since minimum-level LZ4 outperforms gzip in the current appendix, explain why the method and title privilege gzip.
Improve experimental difficulty and reproducibility. Evaluate selection from a harder within-domain pool where irrelevant examples cannot be rejected through coarse domain cues. Report hardware, software versions, parallelism, exact fine-tuning settings for each model, total pairwise-compression count, wall-clock and CPU time, and scaling with source and target-set size. Release code, configurations, selected-example IDs, and raw result logs.
Broader Impact Concerns: The paper does not present an immediate high-risk application, but target-conditioned data selection can amplify properties of the small validation set, including demographic, linguistic, topical, or stylistic biases. Compression similarity may also preferentially select near-duplicates or memorized passages, raising provenance, licensing, privacy, and benchmark-contamination concerns when applied to web-scale or proprietary corpora. The paper should discuss these risks and recommend deduplication, provenance tracking, privacy screening, and contamination checks before selected data are used for training. It should also avoid equating computational efficiency with lower total environmental cost until end-to-end selection and fine-tuning resources are measured on common hardware.
Additional Comments: The manuscript would benefit from careful proofreading and tighter terminology. Please distinguish “alignment score” as a heuristic similarity measure from causal or semantic alignment, define the exact NCD variant once and use it consistently, and avoid “significant” unless supported by a statistical test. The qualitative examples should also be discussed honestly: several top-ranked code-generation examples appear only weakly related to executable Python generation.
```

---

## 4. Review of Paper10742 by Reviewer `Rh92`

- **Posted / Modified:** `25 Aug 2026, 17:56` (modified: `02 Sept 2026, 22:15`)
- **Visibility:** `Everyone`
- **Revisions URL:** <https://openreview.net/revisions?id=YtQHztB60Q>

```text
Summary Of Contributions: The paper proposes a novel training data selection algorithm which relies on existing compression algorithms. By comparing the compression rate of the target data and the potential training data together v.s. separately, we can measure the similarity between the data with a lower cost than embedding-based methods but a higher precision than naive n-gram-based methods.
Key strength:
The idea is novel and clean.
The existing experiments can mostly support the claims.
Key weaknesses:
The figures could be further refined.
A naive random baseline is missing.
Are the claims made in the submission supported by accurate, convincing and clear evidence?: Yes
Explain your answer above: The existing experiments can demonstrate that for a given target task, gzip can work better than existing baselines, which is the major claim of the paper.
Would at least some individuals in TMLR's audience be interested in knowing the findings of this paper?: Yes
Explain your answer above: The proposed method is novel and simple. People might want to try this method when training their models.
Requested Changes:
Add a random selection baseline in the main experiment.
The figures can be further refined. Some figures seem to have a low resolution. Some text are out of bound / overlap with other elements.
These changes are not critical.
Broader Impact Concerns: No.
```

---

## 5. Review Approval of Paper10742 by Action Editor `qYmT` (Yen-Chang Hsu)

- **Posted / Modified:** `09 Aug 2026, 17:19` (modified: `09 Aug 2026, 17:19`)
- **Visibility:** `Editors In Chief, Action Editors, Authors`
- **Revisions URL:** <https://openreview.net/revisions?id=KhUUuCiBt6>

```text
Under Review: Appropriate for Review
```
