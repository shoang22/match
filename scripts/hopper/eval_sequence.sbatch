#!/bin/bash
# Sequence evaluation (scripts/match/eval_sequence.py) on Hopper (#79) in one job submission, from the repo root:
#   sbatch scripts/hopper/eval_sequence.sbatch <config> [eval_sequence.py arguments]
# e.g. a temporal checkpoint of the Multiface fine-tune on held-out 8870559, in sliding mode:
#   sbatch scripts/hopper/eval_sequence.sbatch configs/match/eval_sequence_multiface_SEN_a_good_morrow.gin \
#     --gin_bindings "TEMPORAL = True" --gin_bindings "Options.clip_length = 40" \
#     --gin_bindings "MODEL_PATH = 'experiments/match/<NAME>'" --gin_bindings "CKPT = <step>" \
#     --gin_bindings "OUT_DIR = 'experiments/match/eval_sequence/<new folder>'"
# `hop submit` passes no arguments, so jobs submitted with it are files that call this script for their configs:
# eval_multiface_baseline.sbatch and eval_temporal_init_cost.sbatch here.
#
# One A100 80GB: a temporal checkpoint runs on windows of the training clip length (40 frames, #73), which need about
# 63 GiB. Per-frame MATCH fits a smaller card. The eval leaves PYTORCH_CUDA_ALLOC_CONF as the caller sets it (unset
# here, as in the local 4090 runs).
#
# Data and outputs live in <root> = $HOPPER_OUT (set by `hop submit`), else $SCRATCH/match, linked into the checkout as
# data/, assets/ and experiments/, the paths the configs use (as train_temporal_match_multiface.sbatch does). Outputs go
# to the config's OUT_DIR under experiments/. metrics.json's 'resources' section has the run's wall time and peak GPU
# memory. Rendering (TEMPEH coarse-mesh and orbit panels) uses EGL; the videos need an encoder
# (checked below).
#SBATCH --job-name=match-eval
#SBATCH --partition=gpuq
#SBATCH --qos=gpu
#SBATCH --gres=gpu:A100.80gb:1
#SBATCH --cpus-per-task=8         # RAFT for the temporal metrics runs on the CPU
#SBATCH --mem=64G
#SBATCH --time=06:00:00

[ $# -ge 1 ] || { echo "usage: sbatch $0 <config> [eval_sequence.py arguments]" >&2; exit 2; }
# The env name as activate's one argument: sourced without one, it would see this script's arguments and refuse them.
source "$HOME/miniforge/bin/activate" match || { echo "could not activate the match conda env" >&2; exit 1; }
set -eo pipefail

root=${HOPPER_OUT:-${SCRATCH:-/scratch/$USER}/match}
for d in data assets experiments; do
  mkdir -p "$root/$d"
  [ -e "$d" ] || ln -s "$root/$d" "$d"
done
# GPU nodes have no git: `hop submit` passes the commit it checked out as HOPPER_SHA.
echo "commit ${HOPPER_SHA:-$(git rev-parse HEAD 2>/dev/null || echo unknown)} on $(hostname), data in $root"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
# gsplat builds its CUDA kernels on first use: one build per GPU architecture (as the training job, #82), so A100 and
# H100 jobs don't load each other's.
cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1)
export TORCH_EXTENSIONS_DIR="$HOME/.cache/torch_extensions/sm_${cap//./}"

# Encode two frames as the eval's videos are encoded before any GPU work: job 4353589 scored every frame and then
# failed at grid.mp4 (#79). Prints the encoder it used: the ffmpeg on PATH, else (printing why not) OpenCV's own
# FFmpeg. dgx001 has no ffmpeg, and there the ffmpeg/4.2.2-ey module (a cascadelake build) died without output (job
# 4354390). If neither encodes, load Hopper's ffmpeg modules in turn, newest first, and keep the first that encodes;
# stop only if none does, after printing each one's error.
check_video_encoding() { PYTHONPATH=$(pwd) python scripts/hopper/check_video_encoding.py; }
if ! check_video_encoding; then
  encodes=
  if command -v module >/dev/null; then
    for m in ffmpeg/4.4.1-3l ffmpeg/4.2.2-ey ffmpeg/4.2.2-s3; do
      echo "check_video_encoding: trying module $m" >&2
      if module load "$m" && check_video_encoding; then encodes=$m; break; fi
    done
  else
    echo "check_video_encoding: no module command to load Hopper's ffmpeg modules with" >&2
  fi
  [ -n "$encodes" ] || { echo "no ffmpeg encodes the eval videos: stopping before the eval" >&2; exit 1; }
fi

config=$1
shift
PYTHONPATH=$(pwd) PYOPENGL_PLATFORM=egl \
  torchrun --standalone --nnodes=1 --nproc-per-node=1 scripts/match/eval_sequence.py --gin_configs "$config" "$@"
