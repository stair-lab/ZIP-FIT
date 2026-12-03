# Exp 12 status

**As of 12-03-2026 03:25 PST. Exp 12 is DONE.** Host SNAP `skampere3`. Workdir `/lfs/skampere3/0/brando9/zipfit_exp12/`.

**Preregistered verdict: H_AF NOT SUPPORTED.** See `results.md`.

| Stage | State | Detail |
|---|---|---|
| CPU selection | DONE 12-02 21:58 | `results/diagnostics/selection_summary.json` |
| GPU train + generate (21 cells) | DONE 12-02 22:24 | 21/21, 0 failures |
| Lean 4 compile | DONE 12-03 00:56 | 34,107 unique. Positive control 180/186. Negative control 4/5 (`neg3` autoImplicit; PREREG §9) |
| Fidelity judge | DONE 12-03 02:48 | Attempt 1 OOM (GPU 0 taken by another user). Same judge rerun on GPU 6. Gold 98.9% / mismatch 0.0%: pass |
| Aggregate + independent QA (SNAP and box) | DONE 02:48 / 02:55 | 0 issues. Means identical |
| Frontier review (D2) | DONE ~03:00 | 2/2 COMMIT AFTER FIXES. Fixes applied |
| autoImplicit-false sensitivity (post hoc, CPU) | DONE 03:03–03:19 | Negative control 0/5. Verdict unchanged (faithful@1 ZIP-FIT−LMR +0.72 [−0.09, +1.74]). compile@1 ZIP-FIT−LMR becomes significant (+2.96 [+1.52, +4.43]). `results/autoimplicit_sensitivity.json` |

**Nothing running.** Possible follow-ups (none started): a near-miss judge control, a larger model for more resolution, and inspecting the 6 gold compile failures.
