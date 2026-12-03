# Exp 12 status

**As of 12-03-2026 03:25 PST.** Host SNAP `skampere3`. Workdir `/lfs/skampere3/0/brando9/zipfit_exp12/`.

**Preregistered verdict: H_AF NOT SUPPORTED.** See `results.md`.

| Stage | State | Detail |
|---|---|---|
| CPU selection | DONE 12-02 21:58 | `results/diagnostics/selection_summary.json` |
| GPU train + generate (21 cells) | DONE 12-02 22:24 | 21/21, 0 failures |
| Lean 4 compile | DONE 12-03 00:56 | 34,107 unique. Positive control 180/186. Negative control 4/5 (`neg3` autoImplicit; PREREG §9) |
| Fidelity judge | DONE 12-03 02:48 | Attempt 1 OOM (GPU 0 taken by another user). Same judge rerun on GPU 6. Gold 98.9% / mismatch 0.0%: pass |
| Aggregate + independent QA (SNAP and box) | DONE 02:48 / 03:00 | 0 issues. Means identical |
| Frontier review (D2) | DONE 03:15 | 2/2 COMMIT AFTER FIXES. Fixes applied |
| autoImplicit-false sensitivity (post hoc, CPU) | RUNNING since 03:20 | `run_noai.sh` (nohup). 4,465 compiled keys to recheck. Log `out/logs/noai.log`. Result `out/autoimplicit_sensitivity.json` |

**Next step for whoever picks this up:**
- Wait until `out/logs/noai.log` shows `EXIT 0`.
- Copy `out/autoimplicit_sensitivity.json` to `results/`.
- Fill in the sensitivity section of `results.md`, push, then set this row to DONE.
