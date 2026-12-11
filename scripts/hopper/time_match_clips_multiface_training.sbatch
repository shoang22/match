#!/bin/bash
# A short run of each attention-off cell of the 2x2 on Multiface (#86) on one contrib-H100 card: step time, peak GPU
# memory of a training step and of a validation pass, and host RAM at clip length 40, before their full runs. The
# temporal cells' timing job is scripts/hopper/time_multiface_training.sbatch (#82); this one runs the same short run
# (same card, steps, validation clips and logging) on the two per-frame configs, one after the other. From the repo root:
#   sbatch scripts/hopper/time_match_clips_multiface_training.sbatch
# or: hop submit scripts/hopper/time_match_clips_multiface_training.sbatch --tag timing-match-clips-h100
#
# Each cell trains 8 steps on all the training data, validates 2 clips of each validation set and saves one
# checkpoint at step 8, into experiments/match/timing_match_clips_multiface_{temporal_loss,no_loss}_<job id>. The loss
# cell goes first: it costs at least what the loss-off cell does. A cell that fails doesn't stop the other; the job
# then fails. The job log has each step's duration and each validation set's duration and peak memory; the training
# peaks are Resources/GPU/peak_allocated(GB) in each run's TensorBoard events. Host RAM: sacct -j <job id> -o MaxRSS.
# Time: #73 measured a temporal step at clip 40 at 71 s and a validation clip at 270 s on an A100, so one cell is
# about 30 min there with startup, and an H100 is faster; two cells get 2 h.
#SBATCH --job-name=match-timing-clips
#SBATCH --partition=contrib-H100
#SBATCH --qos=gpu
#SBATCH --gres=gpu:H100.80gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=200G
#SBATCH --time=02:00:00
set -o pipefail

steps=8
status=0
for cell in temporal_loss no_loss; do
  case $cell in
    temporal_loss) config=configs/match/train_match_clips_multiface_temporal_loss_hopper.gin ;;
    no_loss) config=configs/match/train_match_clips_multiface_hopper.gin ;;
  esac
  echo "=== $cell: $config"
  bash scripts/hopper/train_temporal_match_multiface.sbatch "$config" \
    --gin_bindings "NAME = 'timing_match_clips_multiface_${cell}_${SLURM_JOB_ID:?}'" \
    --gin_bindings "Options.max_train_steps = $steps" \
    --gin_bindings "Options.save_freq = $steps" \
    --gin_bindings "Options.eval_freq = $steps" \
    --gin_bindings "Options.max_val_steps = 2" \
    --gin_bindings "Options.log_freq = 1" || { status=$?; echo "=== $cell failed with exit status $status" >&2; }
done
exit $status
