#!/bin/bash
#SBATCH --job-name=zipfit-p1-select
#SBATCH --partition=normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/users/brando9/zipfit_p1/logs/%x_%j.out
set -euo pipefail
source /scratch/users/brando9/zipfit_p1/repo/experiments/11_tmlr_major_revision_phase1_start_29Nov2026/sherlock/common.sh
echo "[select] start $(date) on $(hostname)"
if [ ! -x "$ROOT/venv/bin/python" ]; then
  python3 -m venv "$ROOT/venv"
  "$ROOT/venv/bin/pip" install -q --upgrade pip
  "$ROOT/venv/bin/pip" install -q "torch==2.6.0" "transformers==4.57.6" peft datasets scikit-learn scipy rank_bm25 lz4 zstandard sentence-transformers numpy
fi
PY=$ROOT/venv/bin/python
$PY -c "import torch,transformers,peft,datasets;print('torch',torch.__version__,'tf',transformers.__version__,'peft',peft.__version__)"
if [ ! -f "$MODEL/config.json" ]; then
  $PY -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-1.5B', local_dir='$MODEL')"
fi
$PY "$EXP/select_and_diagnose.py" --out_dir "$OUT" --tokenizer "$MODEL" --budget_tokens 2000000 --workers "${SLURM_CPUS_PER_TASK:-16}"
echo "[select] done $(date)"
