"""The sequence run's RAFT accuracy check: CPU tests with a made-up answer key and made-up flow.

The collector sees one FrameContext per source frame. For each consecutive pair it gets the answer key (the true
per-pixel motion of the rendered texels, with the rendered opacity, depth and face area of each pixel) and the
flow estimated on the rendered video of each held-out camera, and returns the 'raft_check' section of
metrics.json: the median end-point error on skin per pair, in px and mm, and a pass/fail against the threshold.
Both inputs are injected here, so the scores are known by hand, except in the CUDA test at the end, which renders
the answer key of the surfel plane (tests/surfel_plane.py) with the real renderer.
"""
import math
from types import SimpleNamespace

import pytest
import torch

from match.sequence_eval.context import FrameContext, HeldOutView
from match.sequence_eval.flow_check import AnswerKey, RaftAccuracyCheck
from match.sequence_eval.metrics import TexelRegion

H, W = 40, 48
CAMERAS = ['402040', '401905']
FRAMES = ['32885', '32897', '32909']
FXFYCXCY = torch.tensor([1.5, 1.8, 0.5, 0.5])  # fx = 1.5 * W = 72 px
SKIN = TexelRegion('fitting_region_skin', torch.ones(10, dtype=torch.bool))


def smooth_flow():
    """(V, 2, H, W) flow of a few pixels that changes by 0.01 px per pixel: no motion edges."""
    y, x = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing='ij')
    flow = torch.stack([2.0 + 0.01 * x, -1.0 + 0.01 * y])
    return flow[None].repeat(len(CAMERAS), 1, 1, 1)


def answer_key(flow=None, alpha=None, depth_mm=1000.0, skin=None):
    """An answer key for every pair: opaque skin everywhere at depth_mm unless alpha / skin say otherwise."""
    V = len(CAMERAS)
    return AnswerKey(
        flow=smooth_flow() if flow is None else flow,
        alpha=torch.ones(V, 1, H, W) if alpha is None else alpha,
        depth_mm=torch.full((V, 1, H, W), depth_mm),
        regions=(torch.ones(V, 1, H, W) if skin is None else skin),
    )


def contexts(frames=FRAMES):
    out = []
    for i, frame in enumerate(frames):
        g = torch.Generator().manual_seed(i)
        heldout = {camera: HeldOutView(camera, torch.rand(3, H, W, generator=g), torch.rand(3, H, W, generator=g),
                                       torch.ones(1, H, W), torch.eye(4), FXFYCXCY)
                   for camera in CAMERAS}
        out.append(FrameContext(runner=None, frame_index=i, frame_id=frame, batch=None, gaussians={},
                                heldout=heldout, fixed_view_camera=CAMERAS[0], output_frame_indices=[i]))
    return out


def collect(key, estimated_flow, frames=FRAMES, **kwargs):
    """Runs the collector with the answer key `key` and the flow `estimated_flow` (V, 2, H, W) for every pair."""
    def fake_answer_key(earlier, later, regions):
        assert regions.shape == (1, SKIN.texels.numel())
        return key

    def fake_flow_estimator(first, second):
        assert first.shape == second.shape == (len(CAMERAS), 3, H, W)
        return estimated_flow

    kwargs.setdefault('flow_estimator', fake_flow_estimator)
    collector = RaftAccuracyCheck(SKIN, answer_key=fake_answer_key, **kwargs)
    for ctx in contexts(frames):
        collector.add_frame(ctx)
    return collector.finish()


def test_flow_equal_to_the_answer_key_scores_zero_and_passes():
    key = answer_key()

    sections = collect(key, key.flow.clone())

    assert list(sections) == ['raft_check']
    check = sections['raft_check']
    assert list(check['per_pair']) == FRAMES[1:]
    for previous, frame in zip(FRAMES, FRAMES[1:]):
        pair = check['per_pair'][frame]
        assert pair['previous_frame'] == previous
        assert pair['median_px'] == 0 and pair['median_mm'] == 0
        assert pair['n_pixels'] == len(CAMERAS) * H * W
        assert sorted(pair['per_camera']) == sorted(CAMERAS)
    assert check['summary']['median_px'] == 0 and check['summary']['median_mm'] == 0
    assert check['threshold_mm'] == 1.0
    assert check['pass'] is True


def test_errors_convert_to_mm_with_the_rendered_depth_and_fail_above_the_threshold():
    key = answer_key(depth_mm=900.0)
    off_by_5_px = key.flow + torch.tensor([3.0, 4.0])[None, :, None, None]

    check = collect(key, off_by_5_px)['raft_check']

    # 5 px at 900 mm depth with fx = 1.5 * 48 = 72 px is 5 * 900 / 72 = 62.5 mm.
    for pair in check['per_pair'].values():
        assert math.isclose(pair['median_px'], 5.0, rel_tol=1e-5)
        assert math.isclose(pair['median_mm'], 62.5, rel_tol=1e-5)
        for camera in CAMERAS:
            assert math.isclose(pair['per_camera'][camera]['median_mm'], 62.5, rel_tol=1e-5)
    assert math.isclose(check['summary']['median_mm'], 62.5, rel_tol=1e-5)
    assert check['pass'] is False


def test_a_lower_threshold_fails_an_error_the_default_passes():
    key = answer_key(depth_mm=720.0)
    off_by_0_9_mm = key.flow + torch.tensor([0.09, 0.0])[None, :, None, None]  # 0.09 px * 720 mm / 72 px

    assert collect(key, off_by_0_9_mm)['raft_check']['pass'] is True
    assert collect(key, off_by_0_9_mm, threshold_mm=0.5)['raft_check']['pass'] is False


def test_pixels_that_are_not_near_opaque_are_not_scored():
    alpha = torch.ones(len(CAMERAS), 1, H, W)
    alpha[:, :, :, :10] = 0.9  # a translucent band: the answer key there blends texels with background
    key = answer_key(alpha=alpha)
    wrong_in_band = key.flow.clone()
    wrong_in_band[:, :, :, :10] += 20.0

    pair = collect(key, wrong_in_band)['raft_check']['per_pair'][FRAMES[1]]

    assert pair['median_px'] == 0 and pair['median_mm'] == 0
    assert pair['n_pixels'] == len(CAMERAS) * H * (W - 10)


def test_pixels_near_a_motion_edge_are_not_scored():
    # The left half stands still, the right half moves 8 px right: RAFT blurs the jump over a few pixels.
    flow = torch.zeros(len(CAMERAS), 2, H, W)
    flow[:, 0, :, W // 2:] = 8.0
    key = answer_key(flow=flow)
    blurred = flow.clone()
    blurred[:, 0, :, W // 2 - 2:W // 2 + 2] = 4.0

    check = collect(key, blurred)['raft_check']

    pair = check['per_pair'][FRAMES[1]]
    assert pair['median_px'] == 0 and pair['median_mm'] == 0
    assert 0 < pair['n_pixels'] < len(CAMERAS) * H * (W - 4)
    assert check['scored_pixels']['motion_edge_radius_px'] >= 2


def test_only_skin_is_scored():
    skin = torch.ones(len(CAMERAS), 1, H, W)
    skin[:, :, :H // 4] = 0.2  # mostly eye texels at the top
    key = answer_key(skin=skin)
    wrong_off_skin = key.flow.clone()
    wrong_off_skin[:, :, :H // 4] += 20.0

    pair = collect(key, wrong_off_skin)['raft_check']['per_pair'][FRAMES[1]]

    assert pair['median_px'] == 0
    assert pair['n_pixels'] == len(CAMERAS) * (H - H // 4) * W


def test_the_summary_is_the_median_over_pairs_and_counts_the_opaque_skin_before_motion_edges():
    key = answer_key(depth_mm=720.0)  # 1 px is 10 mm
    flows = iter([key.flow + 1.0 / 2 ** 0.5, key.flow + 3.0 / 2 ** 0.5])  # 1 px off, then 3 px off

    sections = collect(key, None, flow_estimator=lambda first, second: next(flows))

    check = sections['raft_check']
    assert math.isclose(check['summary']['median_px'], 2.0, rel_tol=1e-5)  # the mean of the middle two
    assert math.isclose(check['summary']['median_mm'], 20.0, rel_tol=1e-5)
    assert check['per_pair'][FRAMES[1]]['n_opaque_region_pixels'] == len(CAMERAS) * H * W


def test_a_single_frame_has_no_pairs_and_does_not_pass():
    key = answer_key()

    check = collect(key, key.flow, frames=FRAMES[:1])['raft_check']

    assert check['per_pair'] == {}
    assert math.isnan(check['summary']['median_mm'])
    assert check['pass'] is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason='the Gaussian rasterizer needs CUDA')
def test_the_rendered_answer_key_is_each_texels_motion_in_each_frames_head_crop():
    from match.models.gsplat_renderer.gsplat_renderer import GSplatRenderer
    import surfel_plane

    shift, crop_shift_px = (0.03, 0.0, 0.0), (5.0, -3.0)
    first = surfel_plane.plane()
    second = dict(first, xyz=first['xyz'] + torch.tensor(shift, device='cuda')[None, None, :, None, None])
    cameras = [surfel_plane.camera(), surfel_plane.camera(crop_shift_px)]
    renderer = GSplatRenderer(twoDgs=True)
    runner = SimpleNamespace(get_unwrapped_model=lambda: SimpleNamespace(gs_renderer=renderer))
    ctxs = []
    for i, (gaussians, (C2W, fxfycxcy)) in enumerate(zip([first, second], cameras)):
        view = HeldOutView(CAMERAS[0], torch.zeros(3, surfel_plane.H, surfel_plane.W), None, None, C2W[0, 0],
                           fxfycxcy[0, 0])
        ctxs.append(FrameContext(runner=runner, frame_index=i, frame_id=FRAMES[i], batch=None, gaussians=gaussians,
                                 heldout={CAMERAS[0]: view}, fixed_view_camera=CAMERAS[0], output_frame_indices=[i]))
    fx_px = surfel_plane.FXFYCXCY[0] * surfel_plane.W  # 64 px at Z = 1 m
    # The plane moves fx * 0.03 = 1.92 px right; the crop moving (5, -3) px moves the image by (-5, 3).
    true_flow = torch.tensor([fx_px * shift[0] / surfel_plane.Z - crop_shift_px[0], -crop_shift_px[1]])
    one_px_off = (true_flow + torch.tensor([1.0, 0.0]))[None, :, None, None].expand(1, 2, surfel_plane.H, surfel_plane.W)

    everything = TexelRegion('all', torch.ones(first['xyz'].shape[-2], dtype=torch.bool))
    collector = RaftAccuracyCheck(everything, flow_estimator=lambda a, b: one_px_off)
    for ctx in ctxs:
        collector.add_frame(ctx)
    pair = collector.finish()['raft_check']['per_pair'][FRAMES[1]]

    assert pair['n_pixels'] == surfel_plane.H * surfel_plane.W
    assert math.isclose(pair['median_px'], 1.0, abs_tol=1e-3)
    assert math.isclose(pair['median_mm'], 1000.0 / fx_px, rel_tol=1e-3)  # 1 px at 1 m depth
