"""The sequence run's image-quality collector on held-out views with no foreground (#79).

The Multiface release has blank (all-black) frames, e.g. camera 400016 of 002914589 at frame 078651. The dataset
takes dark studio background out of the mask (#76), which leaves such a view with an empty mask: it can't be scored,
and the run must say so instead of failing at the last frame. CPU.
"""
import math

import pytest
import torch

from match.sequence_eval.context import FrameContext, HeldOutView
from match.sequence_eval.metrics import ImageMetrics

H, W = 64, 64
FRAMES = ['078645', '078648', '078651']
CAMERAS = ['400016', '400042']


def image(seed):
    return torch.rand(3, H, W, generator=torch.Generator().manual_seed(seed))


def mask(empty=False):
    m = torch.zeros(1, H, W)
    if not empty:
        m[:, 16:48, 16:48] = 1.0
    return m


def collect(blank=()):
    """ImageMetrics over FRAMES x CAMERAS; the (frame, camera) views in `blank` have an empty mask."""
    collector = ImageMetrics()
    for i, frame in enumerate(FRAMES):
        heldout = {}
        for j, camera in enumerate(CAMERAS):
            real = torch.zeros(3, H, W) if (frame, camera) in blank else image(10 * i + j)
            heldout[camera] = HeldOutView(camera, image(100 + 10 * i + j), real, mask((frame, camera) in blank),
                                          torch.eye(4), torch.tensor([1.0, 1.0, 0.5, 0.5]))
        collector.add_frame(FrameContext(runner=None, frame_index=i, frame_id=frame, batch=None, gaussians={},
                                         heldout=heldout, fixed_view_camera=CAMERAS[0], output_frame_indices=[i]))
    return collector.finish()


def test_a_view_with_no_foreground_is_listed_as_unscored_and_left_out_of_its_cameras_summary():
    full = collect()
    with_blank = collect(blank={(FRAMES[2], CAMERAS[0])})

    assert with_blank['unscored_views'] == [
        {'frame': FRAMES[2], 'camera': CAMERAS[0], 'reason': 'the mask has no foreground pixels'}]
    assert all(math.isnan(v) for v in with_blank['per_frame'][FRAMES[2]][CAMERAS[0]].values())
    scored = [full['per_frame'][f][CAMERAS[0]]['psnr'] for f in FRAMES[:2]]
    assert with_blank['summary'][CAMERAS[0]]['psnr']['mean'] == pytest.approx(sum(scored) / 2)
    assert with_blank['summary'][CAMERAS[1]] == full['summary'][CAMERAS[1]]


def test_a_run_whose_views_all_have_foreground_lists_none_unscored():
    assert collect()['unscored_views'] == []
