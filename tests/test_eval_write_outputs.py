"""The eval run's last step, writing its files (#79): the scores must not depend on the videos encoding.

On Hopper (job 4353589) every task scored all its frames, then failed encoding grid.mp4, which came before
metrics.json, so 20 GPU-minutes per sequence left no scores. CPU; imports the script, which needs assets/.
"""
import json
from pathlib import Path

import pytest

if not Path('assets').exists():
    pytest.skip('assets/ is missing; see the worktree section of CLAUDE.md', allow_module_level=True)

import eval_sequence_script  # noqa: E402

eval_sequence = eval_sequence_script.load()


class Video:
    def __init__(self, fails=False):
        self.fails = fails
        self.finished = False

    def finish(self):
        if self.fails:
            raise RuntimeError('ffmpeg could not encode')
        self.finished = True


def metrics():
    """metrics.json of a flicker-only run on 3 frames, with the sections the plots draw."""
    pair = {source: {'raw_flicker': 0.01, 'flow_aligned_error': 0.01} for source in ('prediction', 'real')}
    return {
        'frames': ['000003', '000006', '000009'],
        'heldout_cameras': [],
        'temporal': {'camera': '400029', 'per_pair': {'000006': {'previous_frame': '000003', **pair},
                                                      '000009': {'previous_frame': '000006', **pair}}},
        'jitter': {'units': 'mm', 'per_frame': {'000006': {'tempeh': 1.0, 'offset': 0.5, 'final': 1.2}}},
    }


def test_metrics_json_is_written_before_the_videos_so_a_failed_encoding_keeps_the_scores(tmp_path):
    with pytest.raises(RuntimeError, match='ffmpeg'):
        eval_sequence.write_outputs(tmp_path, Video(fails=True), Video(), metrics())

    written = json.loads((tmp_path / 'metrics.json').read_text())
    assert written['frames'] == ['000003', '000006', '000009']


def test_both_videos_are_finished_when_they_encode(tmp_path):
    video, preview = Video(), Video()

    eval_sequence.write_outputs(tmp_path, video, preview, metrics())

    assert video.finished and preview.finished
    assert (tmp_path / 'metrics.json').is_file()
