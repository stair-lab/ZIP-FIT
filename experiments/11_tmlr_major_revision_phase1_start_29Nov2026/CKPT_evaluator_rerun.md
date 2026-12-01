# ZIP-FIT Phase 1 evaluator rerun (11-30-2026)

Date: 11-30-2026

**As of 11-30-2026 (Pacific)**

## Goal

Measure preregistered HumanEval-B pass rates with a functioning Sherlock evaluator.

## What ran

Grok Bot completed 33/33 original cells. Grok 4.7 in T3 Code re-aggregated the receipts. The same-host positive control isolated the Python shared-library failure.

## Results

Original executor: 0/82 canonical passes. Corrected executor: 82/82 canonical passes and 0/10 trivial negative passes. Corrected model scores are pending. Sherlock array `54268564_[0-32%4]` and aggregation `54268569` are queued.

## Stuck or blocked

Waiting for the Sherlock allocation. No corrected cells have reported scores yet.

## Next steps

Check `squeue -j 54268564,54268569`; inspect the first fit log and controls under `/scratch/users/brando9/zipfit_p1/out_executor_fix_11-30-2026/logs`. Collect all 33 corrected receipts and the aggregate before issuing a hypothesis verdict.

## Brando to-do

None. The corrected allocation was approved on 11-30-2026.
