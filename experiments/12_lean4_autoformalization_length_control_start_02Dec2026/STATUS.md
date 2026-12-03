# Exp 12 status

**As of 12-02-2026 23:00 PST.** Host SNAP `skampere3`. Workdir `/lfs/skampere3/0/brando9/zipfit_exp12/`.

| Stage | State | Detail |
|---|---|---|
| CPU selection | DONE 21:58 | Pool of 114,656 Lean NL-FL docs (2,028 removed for 13-gram overlap with ProofNet#); 6 selectors at 2M tokens. `out/diagnostics/selection_summary.json` |
| GPU train + generate (21 cells) | DONE 22:24 | 21/21 cells, 0 failures, B200 GPUs 0/1/6 |
| Lean 4 compile | RUNNING since 22:24 | 34,107 unique candidates. ~140/min with 2 overlapping `lean_check.py` processes (pids 1157331 smoke run, 1346693 main). Node load ~350. Log `out/logs/lean.log`, cache `out/lean/compile_cache.jsonl` |
| Fidelity judge (Qwen3.6-27B, GPU 0) | QUEUED | Starts automatically after compile. Log `out/logs/judge.log` |
| Aggregate | QUEUED | Automatic. Writes `out/results.md` and `out/aggregate.json` |
| Independent QA recompute | QUEUED | A detached watcher runs `qa/independent_recompute.py` after `END run_all` and writes `out/qa_recompute.json` |

- **Orchestrator:** `run_all.sh` pid 1147682 (nohup/setsid). It appends progress to `STATUS.txt` in the workdir.
- **Expected finish:** compile ~01:50, judge + aggregate ~02:30 PST 12-03.
- **Next step for whoever picks this up:** after `END run_all` appears in `STATUS.txt`, check that the Lean and judge controls pass the PREREG thresholds. Then compare `out/qa_recompute.json` against `out/aggregate.json`, get one frontier-model review, and only then copy `results.md`, `aggregate.json`, `runs/*/{result.json,train_meta.json}`, `lean/controls.json`, `judge/controls.json` and `diagnostics/` into this folder and push. Generations and caches are large: commit compressed copies.
