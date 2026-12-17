#!/usr/bin/env bash
# Upload what the TCE049 sequence evals (#83, the no-regression check of spec #77) read, from this checkout's
# gitignored data/ into <root> on Hopper (default /scratch/<user>/match):
#   - the TCE049 capture of the Ava-256 quickstart (configs/data/download_ava256_quickstart.gin) with the held-out
#     cameras 402040, 401905 and 402031 (configs/data/download_ava256_heldout.gin): images and foreground masks of its
#     15 cameras, calibration, frame list and the registered meshes correspondence error needs (2.0 GB)
#   - TEMPEH's predictions for SEN_a_good_morrow_to_you_my_boy (configs/tempeh/save_predictions_seq_SEN_a_good_morrow.yml,
#     35 MB) and for the five segments of the 40-frame motion windows (configs/tempeh/save_predictions_seq_TCE049.yml,
#     754 MB): EXP_head001, GAZ_g010_400442_5_head_circles, EXP_free_face, EXP_cheek001, EXP_jaw001
# The assets the evals load (the pretrained uv_res_1024 model, the Sapiens encoder, assets/ava256, ...) come with
# upload_multiface.sh.
#
#   scripts/hopper/upload_tce049.sh <user>@hopper.orc.gmu.edu [<root>]
#
# Rerunnable, deletes nothing on Hopper, and needs an open SSH connection (`hop open`): see upload_paths.sh.
set -euo pipefail

target=${1:?usage: $0 <user>@hopper.orc.gmu.edu [<root>]}
root=${2:-/scratch/${target%%@*}/match}

exec bash "$(dirname "$0")/upload_paths.sh" "$target" "$root" \
  'data/ava-256/20230807--0839--TCE049' \
  data/tempeh_predictions/ava-256/seq_SEN_a_good_morrow/ava-256 \
  data/tempeh_predictions/ava-256/seq_TCE049/ava-256
