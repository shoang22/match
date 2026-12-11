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
# predictions, rerun it to update Hopper. Nothing is deleted on Hopper. It needs an open SSH connection (`hop open`):
# see upload_paths.sh. The TCE049 sequence evals' data comes with upload_tce049.sh.
set -euo pipefail

target=${1:?usage: $0 <user>@hopper.orc.gmu.edu [<root>]}
root=${2:-/scratch/${target%%@*}/match}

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
exec bash "$(dirname "$0")/upload_paths.sh" "$target" "$root" "${UPLOADS[@]}"
