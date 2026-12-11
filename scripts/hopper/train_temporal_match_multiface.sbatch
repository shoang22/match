#!/bin/bash
# The temporal MATCH fine-tune on Multiface on Hopper (#73) in one job submission, from the repo root:
#   sbatch scripts/hopper/train_temporal_match_multiface.sbatch [<config> [train_match.py arguments]]
# or, with the hopper skill's `hop`: hop submit scripts/hopper/train_temporal_match_multiface.sbatch --tag multiface
#
# It trains <config>, by default configs/match/train_temporal_match_multiface_hopper.gin, on one A100 80GB, the card
# its clip length was measured on. The trajectory smoothness variant is
# configs/match/train_temporal_match_multiface_temporal_loss_hopper.gin. Arguments after the config are passed on to
# scripts/match/train_match.py, e.g. --gin_bindings "NAME = '<run>'".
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
#SBATCH --gres=gpu:A100.80gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=200G                # DataLoader workers hold whole clips: clips of 40 peaked at 147 GiB of host RAM
#SBATCH --time=5-00:00:00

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
# gsplat compiles its CUDA extension on first use for the card it finds (A100 sm_80, H100 sm_90), so each kind of card
# gets its own build folder.
cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1)
export TORCH_EXTENSIONS_DIR="$HOME/.cache/torch_extensions/sm_${cap//./}"

config=${1:-configs/match/train_temporal_match_multiface_hopper.gin}
shift || true
PYTHONPATH=$(pwd) PYOPENGL_PLATFORM=egl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  torchrun --standalone --nnodes=1 --nproc-per-node=1 scripts/match/train_match.py \
  --gin_configs "$config" "$@"
