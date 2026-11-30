#!/bin/bash
#SBATCH --job-name=zipfit-p1-ft
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=GPU_MEM:48GB|GPU_MEM:80GB
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --array=0-32
#SBATCH --output=/scratch/users/brando9/zipfit_p1/logs/%x_%A_%a.out
set -euo pipefail
source /scratch/users/brando9/zipfit_p1/repo/experiments/11_tmlr_major_revision_phase1_start_29Nov2026/sherlock/common.sh
export HF_HUB_OFFLINE=1
METHODS=(random length_matched_random gzip_level0_control bm25 char_ngram_tfidf embedding_knn dsir zipfit_gzip_l6 zipfit_lz4_l0 zipfit_sym_gzip_l6 base)
SEEDS=(42 43 44)
i=${SLURM_ARRAY_TASK_ID}
METHOD=${METHODS[$((i / 3))]}; SEED=${SEEDS[$((i % 3))]}
echo "[ft] task $i -> $METHOD seed $SEED on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader) $(date)"
$ROOT/venv/bin/python "$EXP/train_and_eval.py" --out_dir "$OUT" --model "$MODEL" --method "$METHOD" --seed "$SEED" \
  --budget_tokens 2000000 --bs 8 --ga 2 --lr 2e-4 --lora_r 64 --n_samples 20 --temperature 0.8 --max_new_tokens 384
echo "[ft] done $(date)"
