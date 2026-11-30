# Sourced by every Phase-1 Slurm script. No secrets here: HF auth (if ever needed) comes from the cached login, never from code.
export ROOT=/scratch/users/brando9/zipfit_p1
export EXP=$ROOT/repo/experiments/11_tmlr_major_revision_phase1_start_29Nov2026
export OUT=$ROOT/out
export HF_HOME=$ROOT/hf
export PIP_CACHE_DIR=/scratch/users/brando9/pip-cache
export MODEL=$ROOT/models/Qwen2.5-1.5B
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
module load python/3.12.1 2>/dev/null || module load python/3.9.0 2>/dev/null || true
