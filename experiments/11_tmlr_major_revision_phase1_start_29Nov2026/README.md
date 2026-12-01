# Experiment 11: ZIP-FIT TMLR #10742 Major Revision — Phase 1 (disjoint HumanEval + all critical baselines)

**Doc link:** <https://github.com/stair-lab/ZIP-FIT/tree/main/experiments/11_tmlr_major_revision_phase1_start_29Nov2026>
**As of:** 11-29-2026 (PT) · **Owner:** Grok Bot (zipfit) · **Status:** `LAUNCHED on Sherlock — see agent-sync claims row for job ids`

**As of 11-30-2026 (PT):** All 33 original cells completed, but the HumanEval executor failed its positive control. See [the diagnosis and corrected run status](results.md).

**TLDR:** Preregistered (see [PREREG.md](PREREG.md)) clean re-test of the ZIP-FIT hypothesis that answers the AE/reviewer complaints: a within-domain Python pool (no C4/WikiText), a frozen **disjoint** HumanEval split (82 target / 82 held-out, SHA-256 hashed, pool 13-gram-decontaminated against all 164), 10 selectors incl. random, length-matched random, gzip level-0 control, BM25, char n-gram TF-IDF, MiniLM kNN, DSIR and three ZIP-FIT variants at a matched 2M-token budget, then LoRA fine-tuning of Qwen2.5-1.5B × 3 seeds and Pass@1/Pass@10 on the held-out 82 with paired bootstrap CIs.

## Files

| File | Purpose |
|---|---|
| `PREREG.md` | Frozen hypothesis, split, budget, decision rule |
| `select_and_diagnose.py` | CPU: build/decontaminate pool, freeze split, run all selectors, timings + diagnostics |
| `train_and_eval.py` | GPU: LoRA FT at matched tokens/steps, HumanEval-B eval; `--aggregate` writes `results.md` |
| `splits/humaneval_split.json` | Frozen A/B ids + hashes |
| `sherlock/launch.sh` | Clone pinned commit on Sherlock, submit select → 33-task GPU array → aggregate |
| `sherlock/*.sbatch`, `sherlock/common.sh` | Slurm jobs; outputs in `/scratch/users/brando9/zipfit_p1/{out,logs}` |

## Run

```bash
# on a Sherlock login node (or via sherlockctl exec)
bash experiments/11_tmlr_major_revision_phase1_start_29Nov2026/sherlock/launch.sh <commit_sha>
```

Local smoke test (CPU, tiny pool/model) passed on 11-29-2026: selection of all 10 methods on a 3,857-doc pool, LoRA train + HumanEval-B eval + aggregate on `trl-internal-testing/tiny-Qwen2ForCausalLM-2.5`; executor check: 82/82 canonical B solutions pass, 0/10 trivial `return None` pass.

## Notes

- No secrets in code. The legacy `experiments/rebuttals/zipfit/ft_and_eval.py` is not used.
- Results (`results.md`, raw `runs/*/result.json`, `diagnostics/selection_summary.json`) will be copied back into this folder when the array finishes.
