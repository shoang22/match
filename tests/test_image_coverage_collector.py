"""The sequence run's image-coverage collector (#80): CPU tests on synthetic held-out views.

Masked image quality mixes two things: how well MATCH renders the pixels its Gaussians cover, and how many pixels of
the mask they don't cover at all (rendered as the white background). The collector splits them, from each held-out
view's rendered opacity, into metrics.json's 'coverage' section.
"""
import math

import pytest
import torch

from match.sequence_eval.context import FrameContext, HeldOutView
from match.sequence_eval.metrics import ImageCoverage

H, W = 8, 10
CAMERAS = ['400016', '400028']
FRAMES = ['049818', '049821']


def view(camera, pred, real, mask, alpha):
    return HeldOutView(camera, pred, real, mask, torch.eye(4), torch.tensor([1.0, 1.0, 0.5, 0.5]), alpha=alpha)


def context(i, frame, views):
    return FrameContext(runner=None, frame_index=i, frame_id=frame, batch=None, gaussians={},
                        heldout={v.camera_id: v for v in views}, fixed_view_camera=views[0].camera_id,
                        output_frame_indices=[i])


def collect(ctxs):
    collector = ImageCoverage()
    for ctx in ctxs:
        collector.add_frame(ctx)
    return collector.finish()


def left_covered_view(camera, covered_cols, covered_error):
    """Mask everywhere; the Gaussians cover the first `covered_cols` columns (opacity 1, 0 elsewhere). The real image
    is grey 0.5; the prediction is off by `covered_error` where covered and white (1.0) where not."""
    real = torch.full((3, H, W), 0.5)
    alpha = torch.zeros(1, H, W)
    alpha[:, :, :covered_cols] = 1.0
    pred = torch.ones(3, H, W)
    pred[:, :, :covered_cols] = 0.5 + covered_error
    return view(camera, pred, real, torch.ones(1, H, W), alpha)


def test_the_uncovered_part_of_the_mask_and_its_share_of_the_error_are_split_from_the_covered_psnr():
    scores = collect([context(0, FRAMES[0], [left_covered_view(CAMERAS[0], covered_cols=6, covered_error=0.1)])])
    frame = scores['coverage']['per_frame'][FRAMES[0]][CAMERAS[0]]
    assert frame['uncovered'] == pytest.approx(0.4)        # 4 of 10 columns
    assert frame['psnr_covered'] == pytest.approx(20.0)    # error 0.1 -> MSE 0.01
    # squared error 0.01 on 6 columns, 0.25 on 4: the uncovered columns hold 1.0 / 1.06 of it
    assert frame['uncovered_error_share'] == pytest.approx(1.0 / 1.06)


def test_only_mask_pixels_count_and_a_fully_covered_view_has_no_uncovered_part():
    real = torch.full((3, H, W), 0.5)
    pred = real.clone()
    pred[:, :, :5] += 0.1
    mask = torch.zeros(1, H, W)
    mask[:, :, :5] = 1.0                       # the uncovered columns lie outside the mask
    alpha = torch.zeros(1, H, W)
    alpha[:, :, :5] = 1.0
    scores = collect([context(0, FRAMES[0], [view(CAMERAS[0], pred, real, mask, alpha)])])
    frame = scores['coverage']['per_frame'][FRAMES[0]][CAMERAS[0]]
    assert frame['uncovered'] == 0.0
    assert frame['uncovered_error_share'] == 0.0
    assert frame['psnr_covered'] == pytest.approx(20.0)


def test_the_summary_averages_each_camera_over_the_frames():
    ctxs = [context(i, frame, [left_covered_view(CAMERAS[0], covered_cols=cols, covered_error=0.1),
                               left_covered_view(CAMERAS[1], covered_cols=10, covered_error=0.01)])
            for i, (frame, cols) in enumerate(zip(FRAMES, [6, 8]))]
    summary = collect(ctxs)['coverage']['summary']
    assert summary[CAMERAS[0]]['uncovered']['mean'] == pytest.approx(0.3)    # 0.4 and 0.2
    assert summary[CAMERAS[1]]['uncovered']['mean'] == 0.0
    assert summary[CAMERAS[1]]['psnr_covered']['mean'] == pytest.approx(40.0)


def test_a_view_without_rendered_opacity_raises():
    bare = HeldOutView(CAMERAS[0], torch.ones(3, H, W), torch.ones(3, H, W), torch.ones(1, H, W), torch.eye(4),
                       torch.tensor([1.0, 1.0, 0.5, 0.5]))
    with pytest.raises(ValueError, match='opacity'):
        collect([context(0, FRAMES[0], [bare])])


def test_an_uncovered_mask_gives_no_covered_psnr():
    scores = collect([context(0, FRAMES[0], [left_covered_view(CAMERAS[0], covered_cols=0, covered_error=0.0)])])
    frame = scores['coverage']['per_frame'][FRAMES[0]][CAMERAS[0]]
    assert frame['uncovered'] == 1.0 and math.isnan(frame['psnr_covered'])


# --- where the opacity comes from: the frame context's held-out views ---

class HalfTransparentRunner:
    """Renders every pixel half covered by a grey 0.4 Gaussian: colour 0.2 + 0.5 * background."""

    def render_gaussians(self, gaussians, C2W, fxfycxcy, height, width, bg_color):
        V = C2W.shape[1]
        bg = torch.tensor(bg_color).reshape(1, 1, 3, 1, 1)
        return {'image': (0.2 + 0.5 * bg).expand(1, V, 3, height, width)}


def test_held_out_views_carry_the_renders_opacity():
    from types import SimpleNamespace
    from match.sequence_eval.context import SequencePlan, build_frame_context
    batch = {'frame': [FRAMES[0]], 'extra_C2W': torch.eye(4).expand(1, 2, 4, 4),
             'extra_fxfycxcy': torch.tensor([1.0, 1.0, 0.5, 0.5]).expand(1, 2, 4),
             'extra_image': torch.zeros(1, 2, 3, H, W), 'extra_mask': torch.ones(1, 2, 1, H, W)}
    plan = SequencePlan(SimpleNamespace(heldout_camera_ids=CAMERAS, frame_ids=FRAMES), schedule=[0],
                        fixed_view_camera=CAMERAS[0])
    ctx = build_frame_context(HalfTransparentRunner(), batch, {}, plan, frame_index=0)
    for camera in CAMERAS:
        assert torch.allclose(ctx.heldout[camera].alpha, torch.full((1, H, W), 0.5))
        assert torch.allclose(ctx.heldout[camera].pred, torch.full((3, H, W), 0.7))   # on white, as before


def test_a_view_with_no_foreground_is_listed_as_unscored_and_left_out_of_its_cameras_summary():
    # a blank frame of the Multiface release: the dataset takes its dark pixels out of the mask (#76, #79)
    blank = view(CAMERAS[0], torch.ones(3, H, W), torch.zeros(3, H, W), torch.zeros(1, H, W), torch.ones(1, H, W))
    ctxs = [context(0, FRAMES[0], [left_covered_view(CAMERAS[0], covered_cols=6, covered_error=0.1)]),
            context(1, FRAMES[1], [blank])]

    coverage = collect(ctxs)['coverage']

    assert coverage['unscored_views'] == [
        {'frame': FRAMES[1], 'camera': CAMERAS[0], 'reason': 'the mask has no foreground pixels'}]
    assert all(math.isnan(v) for v in coverage['per_frame'][FRAMES[1]][CAMERAS[0]].values())
    assert coverage['summary'][CAMERAS[0]]['uncovered']['mean'] == pytest.approx(0.4)
    assert coverage['summary'][CAMERAS[0]]['psnr_covered']['mean'] == pytest.approx(20.0)


def test_a_run_whose_views_all_have_foreground_lists_none_unscored():
    coverage = collect([context(0, FRAMES[0], [left_covered_view(CAMERAS[0], covered_cols=6, covered_error=0.1)])])

    assert coverage['coverage']['unscored_views'] == []
