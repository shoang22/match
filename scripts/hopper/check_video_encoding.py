"""Checks that this machine's ffmpeg encodes the sequence eval's videos, before the eval spends GPU time (#79).

Encodes two small grid frames exactly as scripts/match/eval_sequence.py does (match.sequence_eval.outputs.
GridVideoWriter: JPEG frames, glob input, yuv420p; the ffmpeg on PATH, else OpenCV's own FFmpeg) in a temporary folder.
Prints which encoder it used, and on stderr why the ffmpeg on PATH did not; exits non-zero with both reasons if neither
encodes. Run from the repo root with PYTHONPATH=$(pwd):
    python scripts/hopper/check_video_encoding.py
"""
import sys
import tempfile

import numpy as np

from match.sequence_eval.outputs import GridVideoWriter


def main():
    with tempfile.TemporaryDirectory() as out_dir:
        writer = GridVideoWriter(out_dir, n_frames=2, fps=30)
        for i in range(2):
            writer.write(i, np.full((48, 64, 3), 80 * i, dtype=np.uint8))
        try:
            writer.finish()
        except RuntimeError as e:
            sys.exit(f'check_video_encoding: cannot encode the eval videos: {e}')
    print(f'check_video_encoding: {writer.encoder} encodes the eval videos')


if __name__ == '__main__':
    main()
