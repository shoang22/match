#!/usr/bin/env bash
# Upload what the Multiface fine-tune on Hopper (#73) needs and Hopper cannot download itself, from this checkout's
# gitignored data/ and assets/ into <root> on Hopper (default /scratch/<user>/match):
#   - Sapiens foreground masks and part segmentations (#70) and TEMPEH predictions (#71) of the Multiface subset
#   - the assets training loads: the pretrained uv_res_1024 model, the Sapiens 1B encoder, the Ava-256 template
#     assets, a few FLAME and NeRSemble files that importing MATCH reads,
#     the Sapiens label names and the Multiface validation ids
# The raw subset is not uploaded: Hopper downloads it with scripts/data/download_multiface.py (see the README).
#
#   scripts/hopper/upload_multiface.sh <user>@hopper.orc.gmu.edu [<root>]
#
# Rerunnable: files are compared by checksum and only changed ones are sent, so after regenerating masks or TEMPEH
# predictions, rerun it to update Hopper. Nothing is deleted on Hopper. Uploaded files get the upload time as their
# modification time, so scratch purges by age don't take them.
#
# It rides an SSH connection that is already open and never logs in itself (no Duo push): open one with the hopper
# skill's `hop open`, or set HOPPER_CONTROL_PATH to your own ControlMaster socket.
set -euo pipefail

target=${1:?usage: $0 <user>@hopper.orc.gmu.edu [<root>]}
root=${2:-/scratch/${target%%@*}/match}
control_path=${HOPPER_CONTROL_PATH:-$HOME/.ssh/cm-hopper}
ssh_opts="-o ControlPath=$control_path -o ControlMaster=no -o BatchMode=yes"
cd "$(git rev-parse --show-toplevel)"

UPLOADS=(
  data/sapiens_masks/multiface
  data/sapiens_segmentations/multiface
  data/tempeh_predictions/multiface/subset_stride1/multiface
  assets/multiface
  assets/ava256
  assets/pretrained_models/match/uv_res_1024
  assets/sapiens/checkpoints/torchscript/pretrain/checkpoints/sapiens_1b
  assets/sapiens/segmentation_labels.json
  # opened when match.data is imported or MatchModel is built, though the fine-tune uses no NeRSemble or FLAME data
  assets/nersemble/validation_ids.json
  assets/flame/FLAME_2023.pkl
  assets/flame/head_template_mesh.obj
  assets/flame/landmark_embedding_with_eyes.npy
  assets/flame/mapping_ava2flame.npz
  assets/flame/vertex_groups.json
)

for path in "${UPLOADS[@]}"; do
  [ -e "$path" ] || { echo "missing $path in $(pwd)" >&2; exit 1; }
done
# shellcheck disable=SC2086
ssh $ssh_opts "$target" "mkdir -p $(printf "'$root/%s' " "${UPLOADS[@]%/*}")"
for path in "${UPLOADS[@]}"; do
  echo "== $path"
  # data/ and assets/ may be symlinks (worktrees), so send the resolved path's contents
  src=$(realpath "$path")
  [ -d "$src" ] && src="$src/"
  rsync -rl --checksum --info=stats1 -e "ssh $ssh_opts" "$src" "$target:$root/$path"
done
