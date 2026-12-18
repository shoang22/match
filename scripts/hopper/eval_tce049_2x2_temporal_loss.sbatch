#!/bin/bash
# Spec #77's TCE049 no-regression check (#83) for the 2x2's attention-on cell with the trajectory loss (4357964, #82)
# at checkpoint 001000, on TCE049's six eval sequences (scripts/hopper/eval_tce049.sbatch lists them), one array task
# each, in one submission from the repo root:
#   hop submit scripts/hopper/eval_tce049_2x2_temporal_loss.sbatch --tag eval-tce049-2x2-temporal-loss
# Each 40-frame sequence is one window of the training clip length, as in eval_tce049_temporal_init.sbatch (7 min for
# SEN_a_good_morrow on an A100 80GB, 4357201). Outputs:
# experiments/match/eval_sequence/ticket82_tce049_temporal_match_multiface_temporal_loss_2x2_001000/<segment> on
# $SCRATCH/match. TCE049 is 7.5 fps: report its flicker and jitter, don't judge them.
#SBATCH --job-name=match-eval-tce049-2x2-temporal-loss
#SBATCH --partition=gpuq
#SBATCH --qos=gpu
#SBATCH --gres=gpu:A100.80gb:1
#SBATCH --cpus-per-task=16        # RAFT for the temporal metrics runs on the CPU
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --array=0-5

RUN=temporal_match_multiface_temporal_loss_2x2
CKPT=1000
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec bash scripts/hopper/eval_tce049.sbatch \
  "experiments/match/eval_sequence/ticket82_tce049_${RUN}_$(printf '%06d' "$CKPT")" \
  --gin_bindings "TEMPORAL = True" --gin_bindings "Options.clip_length = 40" \
  --gin_bindings "MODEL_PATH = 'experiments/match/$RUN'" --gin_bindings "CKPT = $CKPT"
