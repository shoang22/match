#!/bin/bash
# The per-frame baseline of #77 (#79): pretrained per-frame MATCH (uv_res_1024, 860k) on the four Multiface eval
# sequences, one array task each, in one submission from the repo root:
#   hop submit scripts/hopper/eval_multiface_baseline.sbatch --tag eval-baseline     (or: sbatch <this file>)
# Each task runs scripts/hopper/eval_sequence.sbatch (data/assets/experiments links, environment) for its config and
# writes to its own folder under experiments/match/eval_sequence/ticket79_baseline_uv_res_1024_run2/ on $SCRATCH/match
# (run2: job 4353589's partial outputs stay in ticket79_baseline_uv_res_1024/).
#   task 0  held-out 8870559, SEN_a_good_morrow_to_you_my_boy (123 frames)
#   task 1  held-out 5372021, SEN_a_good_morrow_to_you_my_boy (138 frames)
#   task 2  held-out 002645310, SEN_a_good_morrow_to_you_my_boy (98 frames)
#   task 3  training subject 002914589, SEN_boy_youre_stirrin_early_a_sleepy_voice_said (136 frames)
# Per-frame MATCH peaks at 12.7 GiB allocated (8870559 on the 4090), so a full A100 40GB is enough. Not a MIG slice:
# MIG has no graphics contexts, which the EGL rendering of the coarse-mesh and orbit panels needs. On the 4090 one
# sequence takes about 9 min (8870559: 3.7 min of frames, 4.2 min of RAFT on the CPU for the temporal metrics). On
# Hopper's A100 40GB (dgx001, job 4353589) the frames took 7.8-12.1 min and the whole task 13-20 min before the video
# encoding, so the limit leaves room for a slower node.
#SBATCH --job-name=match-eval-baseline
#SBATCH --partition=gpuq
#SBATCH --qos=gpu
#SBATCH --gres=gpu:A100.40gb:1
#SBATCH --cpus-per-task=16        # RAFT for the temporal metrics runs on the CPU
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --array=0-3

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
exec bash scripts/hopper/eval_sequence.sbatch "$config" \
  --gin_bindings "OUT_DIR = 'experiments/match/eval_sequence/ticket79_baseline_uv_res_1024_run2/${name#eval_sequence_}'"
