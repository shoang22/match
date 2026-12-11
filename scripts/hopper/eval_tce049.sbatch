#!/bin/bash
# The TCE049 sequence evals of spec #77's no-regression check (#83) on Hopper, one array task per sequence, from the
# repo root:
#   sbatch scripts/hopper/eval_tce049.sbatch <output folder> [eval_sequence.py arguments]
# e.g. a temporal checkpoint of the Multiface fine-tune:
#   sbatch scripts/hopper/eval_tce049.sbatch experiments/match/eval_sequence/<new folder> \
#     --gin_bindings "TEMPORAL = True" --gin_bindings "Options.clip_length = 40" \
#     --gin_bindings "MODEL_PATH = 'experiments/match/<NAME>'" --gin_bindings "CKPT = <step>"
# Each task runs scripts/hopper/eval_sequence.sbatch (data/assets/experiments links, environment) and writes to
# <output folder>/<segment>. `hop submit` passes no arguments, so jobs submitted with it are files that call this one:
# eval_tce049_baseline.sbatch and eval_tce049_temporal_init.sbatch here.
#   task 0     SEN_a_good_morrow_to_you_my_boy, all 40 frames (configs/match/eval_sequence_SEN_a_good_morrow.gin)
#   tasks 1-5  the 40-frame motion windows of configs/match/eval_sequence_motion_TCE049.gin, without its diagnostics
#              (stage-2 sliding, RAFT checks), so they score what task 0 does
# All six use the held-out cameras 402040, 401905 and 402031. TCE049 is 7.5 fps: report its flicker and jitter, don't
# judge them, and never choose a checkpoint on it. Data: scripts/hopper/upload_tce049.sh.
#
# One A100 80GB, which a temporal checkpoint's 40-frame window needs (one window covers a whole sequence here).
# Per-frame MATCH fits a 40 GB card.
#SBATCH --job-name=match-eval-tce049
#SBATCH --partition=gpuq
#SBATCH --qos=gpu
#SBATCH --gres=gpu:A100.80gb:1
#SBATCH --cpus-per-task=16        # RAFT for the temporal metrics runs on the CPU
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --array=0-5

# segment, first frame of the window ('' = the config's whole segment), config
SEQUENCES=(
  "SEN_a_good_morrow_to_you_my_boy '' configs/match/eval_sequence_SEN_a_good_morrow.gin"
  "EXP_head001 120842 configs/match/eval_sequence_motion_TCE049.gin"
  "GAZ_g010_400442_5_head_circles 61406 configs/match/eval_sequence_motion_TCE049.gin"
  "EXP_free_face 126792 configs/match/eval_sequence_motion_TCE049.gin"
  "EXP_cheek001 97149 configs/match/eval_sequence_motion_TCE049.gin"
  "EXP_jaw001 111971 configs/match/eval_sequence_motion_TCE049.gin"
)
[ $# -ge 1 ] || { echo "usage: sbatch $0 <output folder> [eval_sequence.py arguments]" >&2; exit 2; }
out=$1
shift
task=${SLURM_ARRAY_TASK_ID:?run as an array job}
[ -n "${SEQUENCES[$task]:-}" ] || { echo "no sequence for array task $task (tasks 0-$((${#SEQUENCES[@]} - 1)))" >&2; exit 2; }
read -r segment first config <<< "${SEQUENCES[$task]}"
window=()
if [ "$first" != "''" ]; then
  window=(--gin_bindings "SEGMENT = '$segment'" --gin_bindings "FIRST_FRAME = '$first'")
  for diagnostic in raft_check raft_check_3d sliding sliding_3d; do
    window+=(--gin_bindings "build_metric_collectors.$diagnostic = False")
  done
fi
exec bash scripts/hopper/eval_sequence.sbatch "$config" "${window[@]}" \
  --gin_bindings "OUT_DIR = '$out/$segment'" "$@"
