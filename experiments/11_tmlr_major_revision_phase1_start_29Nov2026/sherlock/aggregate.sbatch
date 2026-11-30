#!/bin/bash
#SBATCH --job-name=zipfit-p1-agg
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/users/brando9/zipfit_p1/logs/%x_%j.out
set -euo pipefail
source /scratch/users/brando9/zipfit_p1/repo/experiments/11_tmlr_major_revision_phase1_start_29Nov2026/sherlock/common.sh
$ROOT/venv/bin/python "$EXP/train_and_eval.py" --out_dir "$OUT" --aggregate --results_md "$OUT/results.md"
echo "[agg] wrote $OUT/results.md $(date)"
