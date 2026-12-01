# ZIP-FIT Phase 1 evaluator rerun (11-30-2026)

Date: 11-30-2026

**As of 11-30-2026 (Pacific)**

## Goal

Measure preregistered HumanEval-B pass rates with a functioning Sherlock evaluator.

## What ran

Grok Bot completed 33/33 original cells. Grok 4.7 in T3 Code re-aggregated the receipts. The same-host positive control isolated the Python shared-library failure.

## Results

Original executor: 0/82 canonical passes. Corrected executor: 82/82 canonical passes and 0/10 trivial negative passes. Corrected model scores are pending.

## Stuck or blocked

No current blocker. The corrected array is ready to submit on the approved Sherlock allocation.

## Next steps

Submit with `sherlock/rerun_evaluator_fix.sh`, using the verified remote evaluator and digest. Confirm both job IDs and monitor the array through aggregation.

## Brando to-do

None. The corrected allocation was approved on 11-30-2026.
