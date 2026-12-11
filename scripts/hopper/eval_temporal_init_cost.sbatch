#!/bin/bash
# What evaluating a temporal checkpoint costs (#79): temporal MATCH at initialization (the pretrained per-frame weights
# with fresh temporal sublayers, which cost what a fine-tuned checkpoint does) at the Hopper clip length, 40
# (configs/match/train_temporal_match_multiface_hopper.gin), on held-out 8870559's SEN_a_good_morrow_to_you_my_boy
# (123 frames), one array task per inference mode, in one submission from the repo root:
#   hop submit scripts/hopper/eval_temporal_init_cost.sbatch --tag eval-cost     (or: sbatch <this file>)
#   task 0  block: non-overlapping windows of 40 (4 windows, the last shifted inward)
#   task 1  sliding: a window per kept frame (84 windows of 40 for 123 frames)
# Wall time and peak GPU memory are in each run's metrics.json, section 'resources'. Outputs:
# experiments/match/eval_sequence/ticket79_temporal_init_clip40_{block,sliding}_8870559_a100_run2 on $SCRATCH/match (new
# folders: 4353590 and 4354391 were submitted into the ones without a suffix, 4356701 into _run2, all cancelled;
# 4357197 into _a100: block wrote every output, then SIGBUS at exit, and sliding lost the race to link data, #83).
# A window of 40 needs about 63 GiB (#73's validation clip), so one 80 GB card. expandable_segments as in training at
# clip length 40, so that fragmentation of the large window activations doesn't run the card out of memory.
# On gpuq: the H100s are shelved (2026-12-11).
#SBATCH --job-name=match-eval-cost
#SBATCH --partition=gpuq
#SBATCH --qos=gpu
#SBATCH --gres=gpu:A100.80gb:1
#SBATCH --cpus-per-task=16        # RAFT for the temporal metrics runs on the CPU
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --array=0-1

MODES=(block sliding)
task=${SLURM_ARRAY_TASK_ID:?run as an array job}
mode=${MODES[$task]:-}
[ -n "$mode" ] || { echo "no inference mode for array task $task (tasks 0-1)" >&2; exit 2; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec bash scripts/hopper/eval_sequence.sbatch configs/match/eval_sequence_multiface_SEN_a_good_morrow.gin \
  --gin_bindings "TEMPORAL = True" --gin_bindings "Options.clip_length = 40" \
  --gin_bindings "INFERENCE_MODE = '$mode'" \
  --gin_bindings "OUT_DIR = 'experiments/match/eval_sequence/ticket79_temporal_init_clip40_${mode}_8870559_a100_run2'"
