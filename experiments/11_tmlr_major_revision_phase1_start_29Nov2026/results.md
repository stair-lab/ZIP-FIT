# ZIP-FIT Phase 1 evaluator check (11-30-2026)

Date: 11-30-2026

**As of 11-30-2026 (Pacific):** The original 33-cell execution completed, but its HumanEval-B pass scores are invalid. The corrected evaluator passed its controls. Sherlock accepted the corrected 33-cell rerun.

All 33 receipts contain the 82 preregistered HumanEval-B problems. A T3 Code thread using Grok 4.7 reproduced the archived aggregation. Pass@1 and Pass@10 were zero for every method, including the untuned base model. That pattern triggered a positive-control check on the same Sherlock Python environment.

| Sherlock executor | Canonical solutions passed (expected 82/82) | Trivial return-None solutions passed (expected 0/10) |
| --- | ---: | ---: |
| Original | 0/82 | 0/10 |
| With the module library path preserved | 82/82 | 0/10 |

With the original subprocess environment, Python exited **127** while loading `libpython3.12.so.1.0`. Adding the module's `LD_LIBRARY_PATH` allowed the same executable to start. The corrected executor preserves that path and checks a canonical solution before generating predictions. The original zero scores cannot decide the preregistered selector hypothesis.

- Original Sherlock jobs: selection `54141240`, training/evaluation `54141241_[0-32]`, aggregation `54141242`.
- Original analysis receipts: 11 methods × 3 seeds × 82 held-out problems. Read-only replay differed from the stored report only in its timestamp.
- Original and corrected control receipts: [original executor](https://github.com/brando90/sherlock-agent-bridge/actions/runs/46579062167) and [corrected executor](https://github.com/brando90/sherlock-agent-bridge/actions/runs/46579362269).
- Rerun uses the same Qwen2.5-1.5B model, frozen selections and split, 33 cells, and training/evaluation settings. It writes to a new directory and uses at most four Slurm-assigned GPUs, one per cell, capped at 30 minutes per cell. No paid model calls are scheduled.

## Corrected run submitted (11-30-2026)

**As of 11-30-2026 (Pacific):** Array `54268564_[0-32%4]` and aggregation job `54268569` were verified in the queue. Output root is `/scratch/users/brando9/zipfit_p1/out_executor_fix_11-30-2026`. Corrected experimental scores are pending. [Sherlock submission receipt](https://github.com/brando90/sherlock-agent-bridge/actions/runs/46579554796) · [Companion Google Doc](https://docs.google.com/document/d/1ieB9u0YtNcj7OsyedxpT_1OgF9kTjIxICyaQjUvwTyg/edit?usp=drivesdk)
