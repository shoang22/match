#!/bin/bash
# The 2x2's attention-on cell with the trajectory loss (4357964, #82) on the four Multiface eval sequences: temporal
# MATCH fine-tuned on Multiface at checkpoint 001000, the lowest multiface_val loss (held-out LPIPS is best early and
# rises after step 1000 while the trajectory terms keep falling). In one submission from the repo root:
#   hop submit scripts/hopper/eval_multiface_2x2_temporal_loss.sbatch --tag eval-2x2-temporal-loss
#   task 0  held-out 8870559, task 1 held-out 5372021, task 2 held-out 002645310, task 3 training subject 002914589
# Sliding windows of the training clip length, 40 (the default for a temporal checkpoint), as #79's cost job measured:
# 45 min for 8870559's 123 frames on an A100 80GB (4357415), so the longest (138 frames) needs about an hour.
# A window of 40 needs about 63 GiB, so one 80 GB card, with expandable_segments as in training at clip length 40.
# Outputs: experiments/match/eval_sequence/ticket82_temporal_match_multiface_temporal_loss_2x2_001000/<sequence> on
# $SCRATCH/match, to compare with pretrained per-frame MATCH (4356700) and the attention-off runs (4500117).
#SBATCH --job-name=match-eval-2x2-temporal-loss
#SBATCH --partition=gpuq
#SBATCH --qos=gpu
#SBATCH --gres=gpu:A100.80gb:1
#SBATCH --cpus-per-task=16        # RAFT for the temporal metrics runs on the CPU
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --array=0-3

RUN=temporal_match_multiface_temporal_loss_2x2
CKPT=1000
CONFIGS=(
  configs/match/eval_sequence_multiface_SEN_a_good_morrow.gin
  configs/match/eval_sequence_multiface_5372021_SEN_a_good_morrow.gin
  configs/match/eval_sequence_multiface_002645310_SEN_a_good_morrow.gin
  configs/match/eval_sequence_multiface_002914589_SEN_boy_youre_stirrin_early.gin
)
task=${SLURM_ARRAY_TASK_ID:?run as an array job}
config=${CONFIGS[$task]:-}
[ -n "$config" ] || { echo "no config for array task $task (tasks 0-$((${#CONFIGS[@]} - 1)))" >&2; exit 2; }
name=$(basename "$config" .gin)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec bash scripts/hopper/eval_sequence.sbatch "$config" \
  --gin_bindings "TEMPORAL = True" --gin_bindings "Options.clip_length = 40" \
  --gin_bindings "MODEL_PATH = 'experiments/match/$RUN'" --gin_bindings "CKPT = $CKPT" \
  --gin_bindings "OUT_DIR = 'experiments/match/eval_sequence/ticket82_${RUN}_$(printf '%06d' "$CKPT")/${name#eval_sequence_}'"
