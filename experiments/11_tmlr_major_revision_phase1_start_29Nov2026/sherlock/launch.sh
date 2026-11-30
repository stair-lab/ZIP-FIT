#!/bin/bash
# Run on a Sherlock login node: clones the pinned commit and submits select -> 33-task GPU array -> aggregate.
set -euo pipefail
COMMIT=${1:?usage: launch.sh <stair-lab/ZIP-FIT commit sha>}
ROOT=/scratch/users/brando9/zipfit_p1
mkdir -p $ROOT/logs $ROOT/out
if [ ! -d $ROOT/repo/.git ]; then git clone -q https://github.com/stair-lab/ZIP-FIT.git $ROOT/repo; fi
cd $ROOT/repo && git fetch -q origin && git checkout -q "$COMMIT"
D=$ROOT/repo/experiments/11_tmlr_major_revision_phase1_start_29Nov2026/sherlock
J1=$(sbatch --parsable $D/select.sbatch)
J2=$(sbatch --parsable --dependency=afterok:$J1 $D/train_eval_array.sbatch)
J3=$(sbatch --parsable --dependency=afterany:$J2 $D/aggregate.sbatch)
echo "SELECT_JOB=$J1 FT_ARRAY_JOB=$J2 AGG_JOB=$J3 COMMIT=$(git rev-parse HEAD)" | tee $ROOT/logs/launch_$(date +%Y%m%d_%H%M%S).txt
