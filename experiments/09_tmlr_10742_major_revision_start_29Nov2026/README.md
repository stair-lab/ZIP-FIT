# `experiments/09_tmlr_10742_major_revision_start_29Nov2026` — TMLR #10742 (`R6xyADAmh5`) OpenReview Record & Major Revision Plan (11-29-2026)

**Doc link:** <https://github.com/stair-lab/ZIP-FIT/blob/main/experiments/09_tmlr_10742_major_revision_start_29Nov2026/README.md>

- **Date:** 11-29-2026
- **As of:** 11-29-2026 (`main`)
- **Submission:** Transactions on Machine Learning Research (TMLR) `#10742` (`R6xyADAmh5`), *"ZIP-FIT: Embedding-Free Data Selection via Compression-Based Alignment"*
- **OpenReview Forum:** <https://openreview.net/forum?id=R6xyADAmh5>
- **Status:** `ACTIVE — REVIEWS SAVED & REVISION PLAN READY; EXECUTION PENDING`

**TLDR:** Archived the verbatim TMLR `#10742` (`R6xyADAmh5`, *"ZIP-FIT: Embedding-Free Data Selection via Compression-Based Alignment"*) decision (**Reject with explicit Resubmission of Major Revision** by Action Editor [AE] Yen-Chang Hsu, `4/4 Yes` on audience interest, `0` author replies posted) and reviews (`6hRP`, `gHwi`, `Rh92`), alongside a 16-item traceability matrix, a 5-phase gated execution plan (`Phase 0` central processing unit [CPU] mechanics and split decontamination -> `Phase 4` `paper_latex/TMLR_2026_ZipFit_v2/` resubmission), and a draft cover letter + point-by-point response template (`[TBD — Phase X]` placeholders for all unrun experiments). Prior submission packages ([DMLR_2026_ZipFit](file:///Users/brandomiranda/ZIP-FIT/paper_latex/DMLR_2026_ZipFit/00_dmlr_zipfit.tex), [TMLR_2026_ZipFit](file:///Users/brandomiranda/ZIP-FIT/paper_latex/TMLR_2026_ZipFit/00_tmlr_zipfit.tex), [01_dmlr_submission](file:///Users/brandomiranda/ZIP-FIT/experiments/01_dmlr_submission/README.md), and [03_tmlr_submission](file:///Users/brandomiranda/ZIP-FIT/experiments/03_tmlr_submission/README.md)) remain fixed and unmodified.

---

## Contents

| Artifact | Purpose |
|---|---|
| [tmlr_10742_reviews_raw.md](file:///Users/brandomiranda/ZIP-FIT/experiments/09_tmlr_10742_major_revision_start_29Nov2026/openreview_tmlr_10742/tmlr_10742_reviews_raw.md) | Verbatim OpenReview decision, approval, and full text of reviews (`qYmT`, `6hRP`, `gHwi`, `Rh92`) |
| [tmlr_10742_reviews.json](file:///Users/brandomiranda/ZIP-FIT/experiments/09_tmlr_10742_major_revision_start_29Nov2026/openreview_tmlr_10742/tmlr_10742_reviews.json) | Machine-readable JSON archive of `#10742` metadata, AE decision, and all 3 reviews |
| [REVISION_PLAN.md](file:///Users/brandomiranda/ZIP-FIT/experiments/09_tmlr_10742_major_revision_start_29Nov2026/REVISION_PLAN.md) | 16-item complaint-to-action matrix, internal code/split findings, and 5-phase gated execution plan |
| [RESPONSE_MATRIX_AND_COVER_LETTER.md](file:///Users/brandomiranda/ZIP-FIT/experiments/09_tmlr_10742_major_revision_start_29Nov2026/RESPONSE_MATRIX_AND_COVER_LETTER.md) | Draft TMLR Major Revision cover letter + point-by-point response template (`[TBD — Phase X]` markers for pending runs) |

---

## Deterministic Verification Commands

```bash
python3 -m json.tool experiments/09_tmlr_10742_major_revision_start_29Nov2026/openreview_tmlr_10742/tmlr_10742_reviews.json > /dev/null
python3 -m pytest -v
python3 example2.py
cmp -s CLAUDE.md AGENTS.md
git diff --check
```
