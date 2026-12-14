# Exp 13 status

**As of 12-13-2026 23:40 PST. RUNNING on SNAP skampere3.** Workdir `/lfs/skampere3/0/brando9/zipfit_exp13/` (live log: `STATUS.txt`, `logs/run13.log`).

| Stage | State | Detail |
|---|---|---|
| PREREG + amendment A1 | DONE | 7e1a790, 8285b24 (mega-QA D1: agy Gemini + cursor-agent, both GO WITH CHANGES) |
| CPU selection | DONE 22:39 | ZIP-FIT recompute identical to Exp 12; top/bottom lenstrat length KS 0.005 |
| Untuned base eval (A1) | DONE 23:04 | `base_cell.sh`, generations only |
| GPU train + generate (18 cells) | RUNNING | 13/18 trained arms + base generated at 23:40 (remaining: ncd_top 43/44, ncd_bottom ×3); ~10 min train + ~3 min gen per cell, 4 at a time on shared GPUs (≥72 GB free). ETA ~00:15 |
| Lean 4 compile (autoImplicit off) | QUEUED | automatic after generation; ETA ~02:30–03:30 |
| Judge (Qwen3.6-27B) | QUEUED | automatic; waits for a GPU with ≥80 GB free; ETA ~04:30–06:00 |
| aggregate13.py | QUEUED | automatic → `out/results_auto.md`, `out/aggregate.json` |
| Independent recompute | QUEUED | `post_qa.sh` (pid 3251833) fires after "END run13" → `out/qa_recompute.json` |

## Processes (SNAP skampere3, user brando9)
- `run13.py` orchestrator pid 87117 (launched by `launch.sh`, nohup). Idempotent: rerun `cd $W && nohup ./launch.sh > logs/run13.log 2>&1 &` only if pid 87117 is gone AND STATUS.txt lacks "END run13"; finished cells are skipped. Kill orphan train/gen children of a dead orchestrator first (only our own pids).
- `post_qa.sh` pid 3251833.

## To resume after it finishes
1. Check `STATUS.txt` for "END run13", `out/lean/controls.json`, `out/judge/controls.json`.
2. Compare `out/qa_recompute.json` with `out/aggregate.json` (means must match; CIs close).
3. Copy `out/{aggregate.json,results_auto.md,qa_recompute.json,diagnostics,lean/controls.json,judge/controls.json}` + `runs/*/{train_meta.json,result.json}` into `results/`; tar raw generations + caches into `results/raw/`.
4. Write `results.md` with the preregistered verdict; frontier review (D2); update `publishability.md`; mark agent-sync claim DONE.

## Side result
Exp 14 (HumanEval 164-vs-82 leakage audit) DONE; see `../14_humaneval_target_eval_leakage_audit_start_13Dec2026/results.md`.
