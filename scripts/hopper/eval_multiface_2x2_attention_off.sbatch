#!/bin/bash
# The 2x2's attention-off cells (#86) on the four Multiface eval sequences: per-frame MATCH fine-tuned on Multiface
# clips, trajectory loss off (4357965) and on (4357966), each at checkpoint 003500, chosen on multiface_val (lowest
# validation loss in both runs, LPIPS within 0.0003 of the best). In one submission from the repo root:
#   hop submit scripts/hopper/eval_multiface_2x2_attention_off.sbatch --tag eval-2x2-attention-off   (or: sbatch <this file>)
# Each task runs scripts/hopper/eval_sequence.sbatch for one run and one sequence, as eval_multiface_baseline.sbatch
# does for pretrained per-frame MATCH, so the two compare directly with the baseline (job 4356700, same eval code):
#   tasks 0-3  match_clips_multiface_2x2                (loss off)
#   tasks 4-7  match_clips_multiface_temporal_loss_2x2  (loss on)
# in the baseline's sequence order: held-out 8870559, 5372021, 002645310, then training subject 002914589.
# Each writes to experiments/match/eval_sequence/ticket86_<run>_<checkpoint>/<sequence> on $SCRATCH/match.
# The cells train without temporal attention, so the eval is per-frame (TEMPORAL and INFERENCE_MODE are the configs'
# own) and fits the baseline's card and limits.
#SBATCH --job-name=match-eval-2x2-attention-off
#SBATCH --partition=gpuq
#SBATCH --qos=gpu
#SBATCH --gres=gpu:A100.40gb:1
#SBATCH --cpus-per-task=16        # RAFT for the temporal metrics runs on the CPU
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --array=0-7

RUNS=(
  match_clips_multiface_2x2
  match_clips_multiface_temporal_loss_2x2
)
CKPT=3500
CONFIGS=(
  configs/match/eval_sequence_multiface_SEN_a_good_morrow.gin
  configs/match/eval_sequence_multiface_5372021_SEN_a_good_morrow.gin
  configs/match/eval_sequence_multiface_002645310_SEN_a_good_morrow.gin
  configs/match/eval_sequence_multiface_002914589_SEN_boy_youre_stirrin_early.gin
)
task=${SLURM_ARRAY_TASK_ID:?run as an array job}
n_tasks=$(( ${#RUNS[@]} * ${#CONFIGS[@]} ))
{ [[ "$task" =~ ^[0-9]+$ ]] && [ "$task" -lt "$n_tasks" ]; } \
  || { echo "no run and sequence for array task $task (tasks 0-$((n_tasks - 1)))" >&2; exit 2; }
run=${RUNS[$((task / ${#CONFIGS[@]}))]}
config=${CONFIGS[$((task % ${#CONFIGS[@]}))]}
name=$(basename "$config" .gin)
ckpt=$(printf '%06d' "$CKPT")
exec bash scripts/hopper/eval_sequence.sbatch "$config" \
  --gin_bindings "MODEL_PATH = 'experiments/match/$run'" --gin_bindings "CKPT = $CKPT" \
  --gin_bindings "OUT_DIR = 'experiments/match/eval_sequence/ticket86_${run}_${ckpt}/${name#eval_sequence_}'"
