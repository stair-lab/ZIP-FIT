#!/bin/bash
# Exp 12 orchestrator (SNAP skampere3). Usage: nohup bash run_all.sh > $W/logs/run_all.log 2>&1 &
# Uses ONLY the GPUs listed in GPUS (idle at launch; re-checked before each cell). Never touches other users' jobs.
set -uo pipefail
W=/lfs/skampere3/0/brando9/zipfit_exp12
CODE=$W/repo/experiments/12_lean4_autoformalization_length_control_start_02Dec2026
OUT=$W/out; PY=$W/venv/bin/python
# skampere3 login env puts CUDA 12.4 libs on LD_LIBRARY_PATH, which breaks the pip cuDNN (SUBLIBRARY_LOADING_FAILED) and
# the CUDA 12.4 nvcc cannot JIT FlashInfer kernels for sm_100 (B200). Use the venv's own libs and CUDA 12.8 nvcc.
unset LD_LIBRARY_PATH
export CUDA_HOME=/usr/local/cuda-12.8
export HF_HOME=$W/hf PATH=/usr/local/cuda-12.8/bin:$HOME/.elan/bin:$PATH LEAN_TMP=$W/leantmp TOKENIZERS_PARALLELISM=false VLLM_USE_FLASHINFER_SAMPLER=0
MODEL=Qwen/Qwen2.5-1.5B
JUDGE=/lfs/skampere3/0/brando9/hf_cache/hub/models--Qwen--Qwen3.6-27B/snapshots/6a9e13bd6fc8f0983b9b99948120bc37f49c13e9
MATHLIB=/dfs/scratch0/brando9/mathlib4
GPUS=(${GPUS_OVERRIDE:-0 1 6})
mkdir -p $OUT/logs $W/models $LEAN_TMP
status() { echo "$(date '+%m-%d-%Y %H:%M:%S %Z') $*" | tee -a $W/STATUS.txt; }
cd $CODE
status "START run_all pid $$ gpus ${GPUS[*]}"
if [ ! -f $OUT/diagnostics/selection_summary.json ]; then
  status "selection start"; $PY select_af.py --out_dir $OUT --tokenizer $MODEL --workers 128 > $OUT/logs/select.log 2>&1 || { status "selection FAILED"; exit 1; }
  status "selection done"
fi
cells=()
for m in random length_matched_random gzip_level0_control bm25 dsir zipfit_gzip_l6 base; do for s in 42 43 44; do cells+=("$m:$s"); done; done
gpu_free() { local used; used=$(nvidia-smi -i $1 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$used" -lt 2000 ]; }
worker() {
  local g=$1; shift
  for c in "$@"; do
    local m=${c%%:*} s=${c##*:} run=$OUT/runs/${c%%:*}_seed${c##*:}
    [ -f $run/generations.json ] && continue
    while ! gpu_free $g; do status "gpu $g busy (other user?), waiting"; sleep 120; done
    mkdir -p $run
    status "cell $m seed $s on gpu $g: train"
    CUDA_VISIBLE_DEVICES=$g $PY train_save.py --out_dir $OUT --model $MODEL --method $m --seed $s --save_dir $W/models/${m}_seed$s > $run/train.out 2>&1 || { status "cell $m $s TRAIN FAILED"; continue; }
    status "cell $m seed $s on gpu $g: generate"
    CUDA_VISIBLE_DEVICES=$g $PY gen_vllm.py --out_dir $OUT --model_dir $W/models/${m}_seed$s --method $m --seed $s > $run/gen.out 2>&1 || { status "cell $m $s GEN FAILED"; continue; }
    rm -rf $W/models/${m}_seed$s
    status "cell $m seed $s done"
  done
}
n=${#GPUS[@]}; pids=()
for i in "${!GPUS[@]}"; do
  mine=(); for j in "${!cells[@]}"; do [ $((j % n)) -eq $i ] && mine+=("${cells[$j]}"); done
  worker ${GPUS[$i]} "${mine[@]}" & pids+=($!)
done
status "gpu workers ${pids[*]}"
wait "${pids[@]}"
ng=$(ls $OUT/runs/*/generations.json 2>/dev/null | wc -l); status "generation finished: $ng/21 cells"
status "lean compile start"; $PY lean_check.py --out_dir $OUT --mathlib $MATHLIB --workers 160 > $OUT/logs/lean.log 2>&1 || status "lean FAILED"
status "lean done: $(tail -1 $OUT/logs/lean.log)"
while ! gpu_free ${GPUS[0]}; do status "judge gpu busy, waiting"; sleep 120; done
status "judge start"; CUDA_VISIBLE_DEVICES=${GPUS[0]} $PY judge.py --out_dir $OUT --judge_model $JUDGE > $OUT/logs/judge.log 2>&1 || status "judge FAILED"
status "judge done: $(tail -1 $OUT/logs/judge.log)"
$PY aggregate.py --out_dir $OUT --results_md $OUT/results.md > $OUT/logs/aggregate.log 2>&1 && status "aggregate done" || status "aggregate FAILED"
status "END run_all"
