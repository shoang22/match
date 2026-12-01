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

import pytest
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


# Columns of each face area's pixels in each camera (block_weights: 6-column blocks, texels 0-3 and 4-7).
AREA_COLUMNS = {'skin': {0: range(0, 12), 1: range(0, 12)}, 'eyes': {0: range(12, 18), 1: range(12, 18)},
                'mouth': {0: range(18, 24)}, 'ears': {1: range(18, 24)}}
LEAVES_THE_IMAGE = {23}  # moving one pixel right, the last column's pixels leave the image


def n_kept(area, excluded_columns):
    excluded = set(excluded_columns) | LEAVES_THE_IMAGE
    return H * sum(len(set(columns) - excluded) for columns in AREA_COLUMNS[area].values())


def translucent(columns):
    alpha = torch.ones(len(CAMERAS), 1, H, W)
    alpha[..., columns] = 0.9  # texels blend with the background
    return {'alpha': alpha}


def background_in(frame, columns):
    masks = [torch.ones(len(CAMERAS), 1, H, W) for _ in FRAMES[:2]]
    masks[frame][..., columns] = 0.0
    return {'masks': masks}


def hidden_in_later_frame():
    # In the later frame, columns 6-11 show another surface that came from 3 px further right: the earlier frame's
    # pixels landing there (columns 5-10) fail the forward-backward test.
    backward = -constant_flow(*RAFT_FLOW)
    backward[:, 0, :, 6:12] = 3.0
    return {'backward': backward}


def motion_boundary():
    # Column 12 moves 1.5 px instead of 1 px: Ruder's test flags the pixels on both sides of the jump.
    forward = constant_flow(*RAFT_FLOW)
    forward[:, 0, :, 12] = 1.5
    return {'forward': forward, 'backward': -constant_flow(*RAFT_FLOW)}


EXCLUSIONS = {
    'not near-opaque': (translucent(slice(6, 12)), range(6, 12)),
    'background in the earlier frame': (background_in(0, slice(6, 12)), range(6, 12)),
    'lands on background in the later frame': (background_in(1, slice(6, 12)), range(5, 11)),
    'fails the forward-backward test': (hidden_in_later_frame(), range(5, 11)),
    'on a motion boundary': (motion_boundary(), range(11, 13)),
}


@pytest.mark.parametrize('case', EXCLUSIONS)
def test_pixels_the_reliability_mask_excludes_are_not_scored_or_credited_to_texels(case):
    inputs, excluded = EXCLUSIONS[case]
    forward = inputs.get('forward', constant_flow(*RAFT_FLOW))
    match_flow = forward.clone()
    match_flow[:, 0, :, list(excluded)] += 10.0  # MATCH is far off on exactly the excluded pixels

    collector, sections = collect(match_flow=match_flow, frames=FRAMES[:2], **inputs)

    sliding = sections['sliding']
    for area in AREA_TEXELS:
        scores = area_scores(sliding, FRAMES[1], area)
        assert scores['n_pixels'] == n_kept(area, excluded)
        assert scores['epe_px'] == 0 and scores['texel_epe_mm'] == 0
    assert sliding['per_pair'][FRAMES[1]]['n_pixels_kept']['all'] == len(CAMERAS) * H * (W - len(
        set(excluded) | LEAVES_THE_IMAGE))
    texels = collector.texel_sliding()
    assert not (texels['epe_mm'] > 0).any()
    if set(range(6, 12)) <= set(excluded):  # texels 1 and 5 draw only columns 6-11: they get no credit
        assert texels['weight'][1] == texels['weight'][5] == 0
        assert math.isnan(texels['epe_mm'][1])
