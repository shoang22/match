"""Checks that this machine's ffmpeg encodes the sequence eval's videos, before the eval spends GPU time (#79).

Encodes two small grid frames exactly as scripts/match/eval_sequence.py does (match.sequence_eval.outputs.
GridVideoWriter: JPEG frames, glob input, yuv420p) in a temporary folder. Prints which ffmpeg it used and its version;
exits non-zero with ffmpeg's own error output if encoding fails. Run from the repo root with PYTHONPATH=$(pwd):
    python scripts/hopper/check_video_encoding.py
"""
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from match.sequence_eval.outputs import GridVideoWriter


def main():
    ffmpeg = shutil.which('ffmpeg')
    if ffmpeg is None:
        sys.exit('check_video_encoding: no ffmpeg on PATH')
    version = subprocess.run([ffmpeg, '-version'], capture_output=True, text=True).stdout.splitlines()[:1]
    with tempfile.TemporaryDirectory() as out_dir:
        writer = GridVideoWriter(out_dir, n_frames=2, fps=30)
        for i in range(2):
            writer.write(i, np.full((48, 64, 3), 80 * i, dtype=np.uint8))
        try:
            writer.finish()
        except RuntimeError as e:
            sys.exit(f'check_video_encoding: {ffmpeg} ({" ".join(version)}) cannot encode the eval videos:\n{e}')
    print(f'check_video_encoding: {ffmpeg} ({" ".join(version)}) encodes the eval videos')


if __name__ == '__main__':
    main()
