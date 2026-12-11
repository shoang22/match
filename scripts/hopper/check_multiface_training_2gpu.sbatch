#!/bin/bash
# A short run of each cell of the 2x2 on Multiface on a full run's GPUs and setup, before the full runs (#82, #86): step
# time, peak GPU memory of a training step and of a validation pass, and host RAM at clip length 40, data parallel on
# 2 A100 80GB. From the repo root:
#   sbatch scripts/hopper/check_multiface_training_2gpu.sbatch
# or: hop submit scripts/hopper/check_multiface_training_2gpu.sbatch --tag check-2gpu
#
# It runs the training job (scripts/hopper/train_temporal_match_multiface.sbatch) on the temporal cell, then the
# attention-off cells with and without the trajectory smoothness loss. The temporal cell with the loss differs from the
# first only in the loss. Each cell trains 8 steps on all the training data with all its DataLoader workers, validates
# 1 clip of each validation set per GPU and saves one checkpoint at step 8, into
# experiments/match/check_2gpu_<cell>_<job id>. A cell that fails doesn't stop the others; the job then fails.
# The job log has each step's duration and peak memory and each validation set's duration and peak memory. Host RAM:
# sacct -j <job id> -o MaxRSS, the largest of the three cells.
# Time: #73 measured a step at clip 40 at 71 s (the first 250 s) and a validation clip at 270 s on one A100, so one cell
# is about 30 min with startup.
#SBATCH --job-name=match-check-2gpu
#SBATCH --partition=gpuq
#SBATCH --qos=gpu
#SBATCH --gres=gpu:A100.80gb:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=240G
#SBATCH --time=02:30:00
set -o pipefail

steps=8
status=0
for cell in temporal match_clips_temporal_loss match_clips; do
  case $cell in
    temporal) config=configs/match/train_temporal_match_multiface_hopper.gin ;;
    match_clips_temporal_loss) config=configs/match/train_match_clips_multiface_temporal_loss_hopper.gin ;;
    match_clips) config=configs/match/train_match_clips_multiface_hopper.gin ;;
  esac
  echo "=== $cell: $config"
  bash scripts/hopper/train_temporal_match_multiface.sbatch "$config" \
    --gin_bindings "NAME = 'check_2gpu_${cell}_${SLURM_JOB_ID:?}'" \
    --gin_bindings "Options.max_train_steps = $steps" \
    --gin_bindings "Options.save_freq = $steps" \
    --gin_bindings "Options.eval_freq = $steps" \
    --gin_bindings "Options.max_val_steps = 1" \
    --gin_bindings "Options.log_freq = 1" || { status=$?; echo "=== $cell failed with exit status $status" >&2; }
done
exit $status
