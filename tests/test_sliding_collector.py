"""The sequence run's sliding diagnostic: CPU tests with made-up rendered motion, made-up RAFT flow and made-up
blending weights.

The collector sees one FrameContext per source frame. For each consecutive pair it gets MATCH's rendered motion
(each pixel's texel motion from the earlier frame to the later one, with the rendered opacity, depth and face area),
RAFT's flow on the real footage of each held-out camera both ways, and a way to credit per-pixel values back to the
texels that drew them. It returns the 'sliding' section of metrics.json: per pair and face area, the end-point error
between MATCH's motion and RAFT's, next to RAFT's forward-backward round-trip error (its noise floor).

Here every pixel is drawn by known texels with known blending weights, so the per-texel and per-area numbers are
known by hand.
"""
import math

import torch

from match.sequence_eval.context import FrameContext, HeldOutView
from match.sequence_eval.flow_check import AnswerKey
from match.sequence_eval.metrics import TexelRegion
from match.sequence_eval.sliding import SlidingDiagnostic

H, W = 16, 24
CAMERAS = ['402040', '401905']
FRAMES = ['32885', '32897', '32909']
FXFYCXCY = torch.tensor([1.5, 1.8, 0.5, 0.5])  # fx = 1.5 * W = 36 px
# 8 texels: camera 0's pixels are drawn by texels 0-3 and camera 1's by texels 4-7, in blocks of 6 columns.
N_TEXELS = 8
AREA_TEXELS = {'skin': [0, 1, 4, 5], 'eyes': [2, 6], 'mouth': [3], 'ears': [7]}
AREAS = [TexelRegion(name, torch.isin(torch.arange(N_TEXELS), torch.tensor(texels)))
         for name, texels in AREA_TEXELS.items()]
RAFT_FLOW = (1.0, 0.0)  # px: RAFT sees everything move one pixel right


def block_weights():
    """(V, H, W, L) blending weights: each pixel fully drawn by the texel of its 6-column block."""
    weights = torch.zeros(len(CAMERAS), H, W, N_TEXELS)
    for v in range(len(CAMERAS)):
        for block in range(4):
            weights[v, :, 6 * block:6 * (block + 1), 4 * v + block] = 1.0
    return weights


def constant_flow(dx, dy):
    return torch.tensor([dx, dy])[None, :, None, None].expand(len(CAMERAS), 2, H, W).clone()


def contexts(frames=FRAMES, masks=None):
    """Frames whose real images are filled with the frame's index (so the fake RAFT knows which way it runs)."""
    out = []
    for i, frame in enumerate(frames):
        mask = torch.ones(len(CAMERAS), 1, H, W) if masks is None else masks[i]
        heldout = {camera: HeldOutView(camera, torch.rand(3, H, W), torch.full((3, H, W), float(i)), mask[v],
                                       torch.eye(4), FXFYCXCY)
                   for v, camera in enumerate(CAMERAS)}
        out.append(FrameContext(runner=None, frame_index=i, frame_id=frame, batch=None, gaussians={},
                                heldout=heldout, fixed_view_camera=CAMERAS[0], output_frame_indices=[i]))
    return out


def collect(match_flow=None, forward=None, backward=None, weights=None, alpha=None, depth_mm=720.0,
            frames=FRAMES, masks=None, **kwargs):
    """Runs the collector on `frames` with the same made-up inputs for every pair.

    match_flow: MATCH's rendered motion (V, 2, H, W); default: equal to RAFT's forward flow.
    forward, backward: RAFT's flow from the earlier frame to the later and back; default: RAFT_FLOW and its reverse.
    weights: (V, H, W, L) blending weights of the texels; default: block_weights().
    alpha: the rendered opacity (V, 1, H, W); default: opaque. depth_mm: the rendered depth (720 mm: 1 px is 20 mm).
    """
    forward = constant_flow(*RAFT_FLOW) if forward is None else forward
    backward = -forward if backward is None else backward
    match_flow = forward.clone() if match_flow is None else match_flow
    weights = block_weights() if weights is None else weights
    alpha = torch.ones(len(CAMERAS), 1, H, W) if alpha is None else alpha

    def fake_motion(earlier, later, regions):
        assert regions.shape == (len(AREAS), N_TEXELS)
        assert int(earlier.frame_id) < int(later.frame_id)
        return AnswerKey(flow=match_flow, alpha=alpha, depth_mm=torch.full((len(CAMERAS), 1, H, W), depth_mm),
                         regions=torch.einsum('vhwl,rl->vrhw', weights, regions.float()))

    def fake_credit(frame, values):
        assert values.shape[0] == len(CAMERAS) and values.shape[-2:] == (H, W)
        return torch.einsum('vkhw,vhwl->lk', values, weights)

    def fake_raft(first, second):
        assert first.shape == second.shape == (len(CAMERAS), 3, H, W)
        return forward if first[0, 0, 0, 0] < second[0, 0, 0, 0] else backward

    collector = SlidingDiagnostic(AREAS, motion=fake_motion, credit=fake_credit, flow_estimator=fake_raft, **kwargs)
    for ctx in contexts(frames, masks):
        collector.add_frame(ctx)
    return collector, collector.finish()


def area_scores(sliding, frame, area='skin'):
    return sliding['per_pair'][frame]['areas'][area]


def test_motion_that_matches_the_flow_has_zero_end_point_error_and_zero_noise_floor():
    collector, sections = collect()

    assert list(sections) == ['sliding']
    sliding = sections['sliding']
    assert list(sliding['per_pair']) == FRAMES[1:]
    for previous, frame in zip(FRAMES, FRAMES[1:]):
        assert sliding['per_pair'][frame]['previous_frame'] == previous
        for area in AREA_TEXELS:
            scores = area_scores(sliding, frame, area)
            assert scores['epe_px'] == 0 and scores['epe_mm'] == 0
            assert scores['noise_floor_px'] == 0 and scores['noise_floor_mm'] == 0
            assert scores['texel_epe_mm'] == 0
            assert scores['n_pixels'] > 0
    assert sliding['summary']['skin']['epe_mm'] == 0
    assert sliding['summary']['skin']['texel_epe_mm'] == 0
    texels = collector.texel_sliding()
    # Texel 3 draws columns 18-23 of camera 0; the last column's pixels move out of the image and are left out.
    assert texels['weight'][3] == 2 * H * 5 and texels['weight'][0] == 2 * H * 6  # summed over both pairs
    assert (texels['epe_mm'] == 0).all()
