#!/bin/bash
# The full run of one cell of the 2x2 on Multiface (#77, #82): per-frame MATCH on clips (temporal attention off), trajectory smoothness loss off.
# `hop submit` passes no arguments to a job, so each cell has a job file of its own. From the repo root:
#   hop submit scripts/hopper/train_multiface_2x2_match_clips.sbatch --tag 2x2-match-clips
# or: sbatch scripts/hopper/train_multiface_2x2_match_clips.sbatch
#
# It runs the training job (scripts/hopper/train_temporal_match_multiface.sbatch) on configs/match/train_match_clips_multiface_hopper.gin
# into experiments/match/match_clips_multiface_2x2, a folder no short run used. Its resources are the training job's: 2 A100 80GB,
# data parallel, for the step budget the config sets inside gpuq's 5 days. Submitting it again resumes the run
# from its latest checkpoint.
#SBATCH --job-name=match-2x2-match-clips
#SBATCH --partition=gpuq
#SBATCH --qos=gpu
#SBATCH --gres=gpu:A100.80gb:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=5-00:00:00
set -eo pipefail

exec bash scripts/hopper/train_temporal_match_multiface.sbatch configs/match/train_match_clips_multiface_hopper.gin \
  --gin_bindings "NAME = 'match_clips_multiface_2x2'"
