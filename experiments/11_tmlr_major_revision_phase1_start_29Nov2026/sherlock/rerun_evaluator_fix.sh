#!/bin/bash
# Reuse the frozen selection artifacts and leave the invalid evaluation intact.
set -euo pipefail
umask 077

trainer=${1:?usage: bash rerun_evaluator_fix.sh /absolute/train_and_eval.py sha256}
expected_digest=${2:?pass the SHA-256 of the verified evaluator}
root=/scratch/users/brando9/zipfit_p1
out="$root/out_executor_fix_11-30-2026"
[[ "$trainer" = /* ]]
printf '%s  %s\n' "$expected_digest" "$trainer" | sha256sum --check

test -s "$root/out/data/humaneval_B.jsonl"
test -s "$root/out/data/pool.jsonl"
test -d "$root/out/selections"
mkdir "$out"
mkdir "$out/logs"
ln -s "$root/out/data" "$out/data"
ln -s "$root/out/selections" "$out/selections"
cp "$trainer" "$out/train_and_eval.py"
export ZIPFIT_RERUN_OUT="$out"

array_job=$(sbatch --parsable --account=sanmi --job-name=zipfit-p1-fix \
    --partition=gpu --gpus=1 '--constraint=GPU_MEM:48GB|GPU_MEM:80GB' \
    --cpus-per-task=8 --mem=64G --time=00:30:00 --array=0-32%4 \
    --output="$out/logs/fit_%A_%a.out" --mail-type=END,FAIL --mail-user=brando.science@gmail.com <<'SLURM'
#!/bin/bash
set -euo pipefail
source /scratch/users/brando9/zipfit_p1/repo/experiments/11_tmlr_major_revision_phase1_start_29Nov2026/sherlock/common.sh
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?Slurm must assign a GPU}"
export HF_HUB_OFFLINE=1
methods=(random length_matched_random gzip_level0_control bm25 char_ngram_tfidf
    embedding_knn dsir zipfit_gzip_l6 zipfit_lz4_l0 zipfit_sym_gzip_l6 base)
seeds=(42 43 44)
index=$SLURM_ARRAY_TASK_ID
method=${methods[$((index / 3))]}
seed=${seeds[$((index % 3))]}
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv
"$ROOT/venv/bin/python" "$ZIPFIT_RERUN_OUT/train_and_eval.py" \
    --out_dir "$ZIPFIT_RERUN_OUT" --model "$MODEL" --method "$method" --seed "$seed" \
    --budget_tokens 2000000 --bs 8 --ga 2 --lr 2e-4 --lora_r 64 \
    --n_samples 20 --temperature 0.8 --max_new_tokens 384
SLURM
)
array_job=${array_job%%;*}
printf 'ARRAY_JOB=%s\n' "$array_job" | tee "$out/job_ids.txt"

aggregate_job=$(sbatch --parsable --account=sanmi --job-name=zipfit-p1-fix-agg \
    --partition=normal --cpus-per-task=2 --mem=8G --time=00:30:00 \
    --dependency="afterok:$array_job" --kill-on-invalid-dep=yes \
    --output="$out/logs/aggregate_%j.out" --mail-type=END,FAIL --mail-user=brando.science@gmail.com <<'SLURM'
#!/bin/bash
set -euo pipefail
source /scratch/users/brando9/zipfit_p1/repo/experiments/11_tmlr_major_revision_phase1_start_29Nov2026/sherlock/common.sh
test "$(find "$ZIPFIT_RERUN_OUT/runs" -name result.json | wc -l)" -eq 33
"$ROOT/venv/bin/python" "$ZIPFIT_RERUN_OUT/train_and_eval.py" --out_dir "$ZIPFIT_RERUN_OUT" \
    --aggregate --results_md "$ZIPFIT_RERUN_OUT/results.md"
SLURM
)
printf 'AGGREGATE_JOB=%s\nOUTPUT=%s\n' "${aggregate_job%%;*}" "$out" | tee -a "$out/job_ids.txt"
