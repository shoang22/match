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
# `hop submit` runs every job of a commit in one worktree, so array tasks and jobs starting together link at the same
# moment: a task that loses the race finds the link made (job 4357197_1 stopped at "ln: ... File exists", #83).
for d in data assets experiments; do
  mkdir -p "$root/$d"
  [ -e "$d" ] || ln -s "$root/$d" "$d" 2>/dev/null || true
  [ "$(readlink -f "$d")" = "$(readlink -f "$root/$d")" ] || { echo "$d is not a link to $root/$d" >&2; exit 1; }
done
# A temp dir of this job's own on the node's local disk (else tmpfs), removed at exit. MatchRunner stages the pretrained
# checkpoint in $TMPDIR/<output folder name>, where safetensors maps it into memory, and multiprocessing keeps its files
# in $TMPDIR. The inherited TMPDIR is on NFS (#79: '.nfs...' busy files at multiprocessing's cleanup) and is shared by
# jobs evaluating the same segment into folders of the same name; both temporal evals of #83 (4357197_0, 4357201)
# died of SIGBUS at exit after writing every output.
private_tmp() {
  local base
  for base in /tmp /dev/shm; do
    [ -d "$base" ] && [ -w "$base" ] || continue
    case $(stat -f -c %T "$base" 2>/dev/null) in nfs*|lustre|gpfs|fuse*|'') continue ;; esac
    mktemp -d "$base/match-eval-${SLURM_JOB_ID:-$$}.XXXXXX" && return
  done
  mktemp -d  # no local disk: a private folder in the inherited TMPDIR
}
TMPDIR=$(private_tmp)
export TMPDIR
trap 'rm -rf "$TMPDIR"' EXIT
echo "temp dir $TMPDIR ($(stat -f -c %T "$TMPDIR")); free: $(df -h --output=avail "$TMPDIR" | tail -n 1 | tr -d ' ') there," \
  "$(df -h --output=avail /dev/shm 2>/dev/null | tail -n 1 | tr -d ' ') in /dev/shm"
# GPU nodes have no git: `hop submit` passes the commit it checked out as HOPPER_SHA.
echo "commit ${HOPPER_SHA:-$(git rev-parse HEAD 2>/dev/null || echo unknown)} on $(hostname), data in $root"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
# gsplat builds its CUDA kernels on first use, one build per GPU architecture (as the training job, #82). Every import
# runs ninja over that build, which rebuilds it when the CUDA headers it depends on look newer, as they can on another
# node. In the shared build on NFS, such a rebuild replaced the library under running jobs: they died of SIGBUS at exit
# (4357199, 4357200, 4357201), and one rebuilding at the same time stopped at 'Stale file handle' (4357304, #83). So
# each job works on its own copy of the shared build, in its temp dir, and never writes the shared one; a rebuild
# (~3 min) stays in the job. The copy leaves out lock files, which torch would wait on.
cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1)
shared_build="$HOME/.cache/torch_extensions/sm_${cap//./}"
export TORCH_EXTENSIONS_DIR="$TMPDIR/torch_extensions"
mkdir -p "$TORCH_EXTENSIONS_DIR"
if [ -d "$shared_build" ]; then
  cp -a "$shared_build/." "$TORCH_EXTENSIONS_DIR/"
  find "$TORCH_EXTENSIONS_DIR" -name lock -type f -delete
fi
echo "gsplat build: a copy of $shared_build in $TORCH_EXTENSIONS_DIR"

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
