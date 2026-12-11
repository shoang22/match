#!/bin/bash
# The temporal MATCH fine-tune on Multiface on Hopper (#73) in one job submission, from the repo root:
#   sbatch scripts/hopper/train_temporal_match_multiface.sbatch [<config> [train_match.py arguments]]
# or, with the hopper skill's `hop`: hop submit scripts/hopper/train_temporal_match_multiface.sbatch --tag multiface
#
# It trains <config>, by default configs/match/train_temporal_match_multiface_hopper.gin, data parallel on two A100 80GB,
# the card its clip length was measured on (#82): one training process per GPU, BATCH_SIZE clips per GPU, so 2 clips per
# step. Hopper allows 8 A100 80GB per user, so the 2x2's four runs fit at once. The other cells:
# configs/match/train_temporal_match_multiface_temporal_loss_hopper.gin and configs/match/train_match_clips_multiface*_hopper.gin.
# Arguments after the config are passed on to scripts/match/train_match.py, e.g. --gin_bindings "NAME = '<run>'".
#
# Data and outputs live in <root> = $HOPPER_OUT (set by `hop submit`), else $SCRATCH/match:
#   <root>/data      the Multiface subset (scripts/data/download_multiface.py), masks, segmentations and TEMPEH predictions
#   <root>/assets    the assets training loads (scripts/hopper/upload_multiface.sh)
#   <root>/experiments/match/<NAME>   checkpoints and logs
# It links them into the checkout as data/, assets/ and experiments/, the paths the configs use. A resubmission resumes
# the run from its latest checkpoint (every Options.save_freq steps); gpuq ends a job after 5 days.
#SBATCH --job-name=match-multiface
#SBATCH --partition=gpuq
#SBATCH --qos=gpu
#SBATCH --gres=gpu:A100.80gb:2
#SBATCH --cpus-per-task=16        # per GPU: the training process, NUM_WORKERS training and 1 worker per validation set
#SBATCH --mem=240G                # DataLoader workers hold whole clips; two runs fit one node (488 GiB for 4 cards)
#SBATCH --time=5-00:00:00

# The env name as activate's one argument: sourced without one, it would see this script's arguments and refuse them.
source "$HOME/miniforge/bin/activate" match || { echo "could not activate the match conda env" >&2; exit 1; }
set -eo pipefail

root=${HOPPER_OUT:-${SCRATCH:-/scratch/$USER}/match}
# `hop submit` runs every job of a commit in one worktree: a job that loses the race to link finds the link made (#83)
for d in data assets experiments; do
  mkdir -p "$root/$d"
  [ -e "$d" ] || ln -s "$root/$d" "$d" 2>/dev/null || true
  [ "$(readlink -f "$d")" = "$(readlink -f "$root/$d")" ] || { echo "$d is not a link to $root/$d" >&2; exit 1; }
done
# A temp dir of this job's own on the node's local disk (else tmpfs), removed at exit, as the eval job has (#83).
# MatchRunner stages the pretrained model and each checkpoint in $TMPDIR/<NAME>, and multiprocessing keeps its files
# in $TMPDIR. The inherited TMPDIR is on NFS and shared by every job: eval jobs there died of SIGBUS at exit (#83).
private_tmp() {
  local base
  for base in /tmp /dev/shm; do
    [ -d "$base" ] && [ -w "$base" ] || continue
    case $(stat -f -c %T "$base" 2>/dev/null) in nfs*|lustre|gpfs|fuse*|'') continue ;; esac
    mktemp -d "$base/match-train-${SLURM_JOB_ID:-$$}.XXXXXX" && return
  done
  mktemp -d  # no local disk: a private folder in the inherited TMPDIR
}
TMPDIR=$(private_tmp)
export TMPDIR
trap 'rm -rf "$TMPDIR"' EXIT
echo "temp dir $TMPDIR ($(stat -f -c %T "$TMPDIR")); free: $(df -h --output=avail "$TMPDIR" | tail -n 1 | tr -d ' ')"
# GPU nodes have no git: `hop submit` passes the commit it checked out as HOPPER_SHA.
echo "commit ${HOPPER_SHA:-$(git rev-parse HEAD 2>/dev/null || echo unknown)} on $(hostname), data in $root"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
# gsplat builds its CUDA kernels on first use, one build per GPU architecture (A100 sm_80, H100 sm_90). Every import
# runs ninja over that build, which rebuilds it when the CUDA headers it depends on look newer, as they can on another
# node. In the shared build on NFS such a rebuild replaced the library under running jobs: they died of SIGBUS at exit,
# and one rebuilding at the same time stopped at 'Stale file handle' (#83). So each job works on its own copy of the
# shared build, in its temp dir, and never writes the shared one; a rebuild (~3 min) stays in the job. The copy leaves
# out lock files, which torch would wait on.
cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1)
shared_build="$HOME/.cache/torch_extensions/sm_${cap//./}"
export TORCH_EXTENSIONS_DIR="$TMPDIR/torch_extensions"
mkdir -p "$TORCH_EXTENSIONS_DIR"
if [ -d "$shared_build" ]; then
  cp -a "$shared_build/." "$TORCH_EXTENSIONS_DIR/"
  find "$TORCH_EXTENSIONS_DIR" -name lock -type f -delete
fi
echo "gsplat build: a copy of $shared_build in $TORCH_EXTENSIONS_DIR"

# gsplat's first import builds it if needed, deleting the build lock first: build the job's copy here, once, so that
# the training processes, which all load that copy, don't compile into it at the same time.
python -c 'import gsplat.cuda._backend'

config=${1:-configs/match/train_temporal_match_multiface_hopper.gin}
shift || true
# one training process per GPU Slurm gave the job (the job sees only those)
gpus=${SLURM_GPUS_ON_NODE:-$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)}
echo "training $config on $gpus GPU(s)"
PYTHONPATH=$(pwd) PYOPENGL_PLATFORM=egl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  torchrun --standalone --nnodes=1 --nproc-per-node="$gpus" scripts/match/train_match.py \
  --gin_configs "$config" "$@"
