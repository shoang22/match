"""Multiface's camera frame rate (`CAMERA_FPS` in match/data/multiface_dataset.py, #74) against the release's audio.

Each sentence sequence has an audio track, audio/<sequence>.wav, recorded with the frames. A sequence's frame count
over its track's length is the cameras' frame rate. Needs a subject's metadata and audio under data/multiface, and
skips without them. 8870559's audio, which holds the evaluation sequence (about 110 MB):
  python scripts/data/download_multiface.py --subjects 8870559 --assets metadata audio --dest data/multiface
Run: conda run -n match python -m pytest -q tests/test_multiface_frame_rate.py
"""
from collections import Counter
from pathlib import Path

import pytest
from scipy.io import wavfile

MULTIFACE_ROOT = Path('data/multiface')
AUDIO = sorted(MULTIFACE_ROOT.glob('*/audio/*.wav'))

if not AUDIO:
    pytest.skip('no Multiface audio under data/multiface; see the module docstring', allow_module_level=True)
if not Path('assets').exists():
    pytest.skip('assets/ is missing; see the worktree section of CLAUDE.md', allow_module_level=True)

from match.data.multiface_dataset import CAMERA_FPS  # noqa: E402  (importing match needs assets/)


def frames_per_second_of_audio(wav: Path) -> float:
    capture_dir = wav.parents[1]
    frame_counts = Counter(line.split()[0] for line in (capture_dir / 'frame_list.txt').read_text().splitlines()
                           if line.strip())
    sample_rate, samples = wavfile.read(wav, mmap=True)
    return frame_counts[wav.stem] / (len(samples) / sample_rate)


@pytest.mark.parametrize('wav', AUDIO, ids=[f'{p.parents[1].name.split("--")[3]}/{p.stem}' for p in AUDIO])
def test_every_sequence_has_camera_fps_frames_per_second_of_its_audio(wav):
    # a track runs a little longer than its frames: 8870559's 50 sentences have 29.8 to 30.0 frames per second of audio
    assert frames_per_second_of_audio(wav) == pytest.approx(CAMERA_FPS, rel=0.01)
