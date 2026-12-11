#!/usr/bin/env bash
# Upload paths of this checkout (relative to its top, e.g. data/... or assets/...) to the same paths under <root> on
# Hopper. The upload scripts here (upload_multiface.sh, upload_tce049.sh) name the paths and call it:
#   scripts/hopper/upload_paths.sh <user>@hopper.orc.gmu.edu <root> <path>...
#
# Rerunnable: files are compared by checksum and only changed ones are sent. Nothing is deleted on Hopper. Uploaded
# files get the upload time as their modification time, so scratch purges by age don't take them. If a path is
# missing locally, it sends nothing.
#
# It rides an SSH connection that is already open and never logs in itself (no Duo push): open one with the hopper
# skill's `hop open`, or set HOPPER_CONTROL_PATH to your own ControlMaster socket.
set -euo pipefail

[ $# -ge 3 ] || { echo "usage: $0 <user>@hopper.orc.gmu.edu <root> <path>..." >&2; exit 2; }
target=$1
root=$2
shift 2
control_path=${HOPPER_CONTROL_PATH:-$HOME/.ssh/cm-hopper}
ssh_opts="-o ControlPath=$control_path -o ControlMaster=no -o BatchMode=yes"
cd "$(git rev-parse --show-toplevel)"

for path in "$@"; do
  [ -e "$path" ] || { echo "missing $path in $(pwd)" >&2; exit 1; }
done
# shellcheck disable=SC2086
ssh $ssh_opts "$target" "mkdir -p $(printf "'$root/%s' " "${@%/*}")"
for path in "$@"; do
  echo "== $path"
  # data/ and assets/ may be symlinks (worktrees), so send the resolved path's contents
  src=$(realpath "$path")
  [ -d "$src" ] && src="$src/"
  rsync -rl --checksum --info=stats1 -e "ssh $ssh_opts" "$src" "$target:$root/$path"
done
