#!/bin/bash
# A short run of the Multiface Hopper fine-tune on one contrib-H100 card (#82): step time, peak GPU memory of a
# training step and of a validation pass, and host RAM, at the Hopper config's clip length. From the repo root:
#   sbatch scripts/hopper/time_multiface_training.sbatch
# or: hop submit scripts/hopper/time_multiface_training.sbatch --tag timing-h100
#
# It runs the training job (scripts/hopper/train_temporal_match_multiface.sbatch) on the real run's setup: all the
# training data, its DataLoader workers and both validation sets, here 2 clips each. It trains 8 steps, validates and
# saves one checkpoint at step 8, into experiments/match/timing_multiface_hopper_<job id>, a new folder every job.
# The job log has each step's duration and each validation set's duration and peak memory; the training peaks are
# Resources/GPU/peak_allocated(GB) in the run's TensorBoard events. Host RAM: sacct -j <job id> -o MaxRSS.
#SBATCH --job-name=match-timing
#SBATCH --partition=contrib-H100
#SBATCH --qos=gpu
#SBATCH --gres=gpu:H100.80gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=200G
#SBATCH --time=01:30:00
set -eo pipefail

steps=8
exec bash scripts/hopper/train_temporal_match_multiface.sbatch configs/match/train_temporal_match_multiface_hopper.gin \
  --gin_bindings "NAME = 'timing_multiface_hopper_${SLURM_JOB_ID:?}'" \
  --gin_bindings "Options.max_train_steps = $steps" \
  --gin_bindings "Options.save_freq = $steps" \
  --gin_bindings "Options.eval_freq = $steps" \
  --gin_bindings "Options.max_val_steps = 2" \
  --gin_bindings "Options.log_freq = 1"
