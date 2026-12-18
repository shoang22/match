#!/bin/bash
# Spec #77's TCE049 no-regression check (#83) for the 2x2's attention-off runs (#86): per-frame MATCH fine-tuned on
# Multiface clips, trajectory loss off and on, each at checkpoint 003500 (chosen on multiface_val), on TCE049's six eval
# sequences, in one submission from the repo root:
#   hop submit scripts/hopper/eval_tce049_2x2_attention_off.sbatch --tag eval-tce049-2x2-attention-off
#   tasks 0-5   match_clips_multiface_2x2                (loss off)
#   tasks 6-11  match_clips_multiface_temporal_loss_2x2  (loss on)
# Each task is eval_tce049.sbatch's task for its sequence (scripts/hopper/eval_tce049.sbatch lists them), with the run's
# checkpoint bound, on eval_tce049_baseline.sbatch's card and limits, so it compares directly with pretrained per-frame
# MATCH (4357198 and 4357414). Outputs: experiments/match/eval_sequence/ticket86_tce049_<run>_003500/<segment> on
# $SCRATCH/match. TCE049 is 7.5 fps: report its flicker and jitter, don't judge them.
#SBATCH --job-name=match-eval-tce049-2x2-attention-off
#SBATCH --partition=gpuq
#SBATCH --qos=gpu
#SBATCH --gres=gpu:A100.40gb:1
#SBATCH --cpus-per-task=16        # RAFT for the temporal metrics runs on the CPU
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --array=0-11

RUNS=(
  match_clips_multiface_2x2
  match_clips_multiface_temporal_loss_2x2
)
CKPT=3500
N_SEQUENCES=6  # eval_tce049.sbatch's array tasks 0-5
task=${SLURM_ARRAY_TASK_ID:?run as an array job}
n_tasks=$(( ${#RUNS[@]} * N_SEQUENCES ))
{ [[ "$task" =~ ^[0-9]+$ ]] && [ "$task" -lt "$n_tasks" ]; } \
  || { echo "no run and sequence for array task $task (tasks 0-$((n_tasks - 1)))" >&2; exit 2; }
run=${RUNS[$((task / N_SEQUENCES))]}
export SLURM_ARRAY_TASK_ID=$((task % N_SEQUENCES))
exec bash scripts/hopper/eval_tce049.sbatch \
  "experiments/match/eval_sequence/ticket86_tce049_${run}_$(printf '%06d' "$CKPT")" \
  --gin_bindings "MODEL_PATH = 'experiments/match/$run'" --gin_bindings "CKPT = $CKPT"
