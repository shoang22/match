"""The sequence run's sliding diagnostic: CPU tests with made-up rendered motion, made-up RAFT flow and made-up
blending weights.

The collector sees one FrameContext per source frame. For each consecutive pair it gets MATCH's rendered motion
(each pixel's texel motion from the earlier frame to the later one, with the rendered opacity, depth and face area),
RAFT's flow on the real footage of each held-out camera both ways, and a way to credit per-pixel values back to the
texels that drew them. It returns the 'sliding' section of metrics.json: per pair and face area, the end-point error
between MATCH's motion and RAFT's, next to RAFT's forward-backward round-trip error (the round-trip floor).

Here every pixel is drawn by known texels with known blending weights, so the per-texel and per-area numbers are
known by hand.
"""
import math

import pytest
import torch

from match.sequence_eval.context import FrameContext, HeldOutView
from match.sequence_eval.frame_pairs import AnswerKey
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

    match_flow: MATCH's rendered motion (V, 2, H, W), or a list of them, one per pair; default: equal to RAFT's
      forward flow.
    forward, backward: RAFT's flow from the earlier frame to the later and back; default: RAFT_FLOW and its reverse.
    weights: (V, H, W, L) blending weights of the texels; default: block_weights().
    alpha: the rendered opacity (V, 1, H, W); default: opaque. depth_mm: the rendered depth (720 mm: 1 px is 20 mm).
    """
    forward = constant_flow(*RAFT_FLOW) if forward is None else forward
    backward = -forward if backward is None else backward
    match_flows = match_flow if isinstance(match_flow, list) else [match_flow] * (len(frames) - 1)
    match_flows = [forward.clone() if flow is None else flow for flow in match_flows]
    weights = block_weights() if weights is None else weights
    alpha = torch.ones(len(CAMERAS), 1, H, W) if alpha is None else alpha

    def fake_motion(earlier, later, regions):
        assert regions.shape == (len(AREAS), N_TEXELS)
        assert int(earlier.frame_id) < int(later.frame_id)
        return AnswerKey(flow=match_flows[frames.index(later.frame_id) - 1], alpha=alpha, depth_mm=torch.full((len(CAMERAS), 1, H, W), depth_mm),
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


def test_motion_that_matches_the_flow_has_zero_end_point_error_and_zero_round_trip_floor():
    collector, sections = collect()

    assert list(sections) == ['sliding']
    sliding = sections['sliding']
    assert list(sliding['per_pair']) == FRAMES[1:]
    for previous, frame in zip(FRAMES, FRAMES[1:]):
        assert sliding['per_pair'][frame]['previous_frame'] == previous
        for area in AREA_TEXELS:
            scores = area_scores(sliding, frame, area)
            assert scores['epe_px'] == 0 and scores['epe_mm'] == 0
            assert scores['round_trip_floor_px'] == 0 and scores['round_trip_floor_mm'] == 0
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


def test_per_texel_sliding_and_per_area_averages_match_a_hand_computation():
    # MATCH's motion is off by a different amount on each block of each camera (px, along x; 1 px is 20 mm).
    errors_px = {(0, 0): 1.0, (0, 1): 2.0, (0, 2): 0.5, (1, 0): 3.0}  # (camera, block); the other blocks: 0
    match_flow = constant_flow(*RAFT_FLOW)
    for (v, block), error in errors_px.items():
        match_flow[v, 0, :, 6 * block:6 * (block + 1)] += error
    # Camera 0's second block is drawn 3/4 by texel 1 (skin) and 1/4 by texel 2 (eyes).
    weights = block_weights()
    weights[0, :, 6:12, 1], weights[0, :, 6:12, 2] = 0.75, 0.25

    collector, sections = collect(match_flow=match_flow, weights=weights, frames=FRAMES[:2])

    texels = collector.texel_sliding()
    # texel 2: 6 columns of its own block at 10 mm, and a quarter of 6 columns at 40 mm: (60 + 60) / 7.5 = 16 mm
    expected_mm = {0: 20.0, 1: 40.0, 2: 16.0, 3: 0.0, 4: 60.0, 5: 0.0, 6: 0.0, 7: 0.0}
    for texel, mm in expected_mm.items():
        assert math.isclose(texels['epe_mm'][texel], mm, abs_tol=1e-9)
    assert math.isclose(texels['weight'][2], H * 7.5)
    sliding = sections['sliding']
    # Skin, credit-weighted: (6*20 + 4.5*40 + 6*60 + 6*0) / (6 + 4.5 + 6 + 6) = 660 / 22.5 mm.
    # Eyes: texel 2's 120 mm over 7.5, texel 6's 0 over 6: 120 / 13.5 mm.
    for area, mm in [('skin', 660 / 22.5), ('eyes', 120 / 13.5), ('mouth', 0.0), ('ears', 0.0)]:
        assert math.isclose(area_scores(sliding, FRAMES[1], area)['texel_epe_mm'], mm, rel_tol=1e-6)
        assert math.isclose(sliding['summary'][area]['texel_epe_mm'], mm, rel_tol=1e-6)
    # Per pixel, skin is camera 0's blocks 0 and 1 and camera 1's blocks 0 and 1: 6 columns each at 1, 2, 3 and 0 px.
    skin = area_scores(sliding, FRAMES[1])
    assert math.isclose(skin['epe_px'], 1.5) and math.isclose(skin['epe_mm'], 30.0)
    assert sliding['summary']['skin']['n_texels_scored'] == 4
    assert sliding['areas'] == {'skin': 4, 'eyes': 2, 'mouth': 1, 'ears': 1}


def test_the_round_trip_floor_is_rafts_round_trip_error_next_to_the_end_point_error():
    # Coming back, RAFT lands 0.3 px below where it started in camera 0 and 2 px below in camera 1, which fails the
    # forward-backward test. MATCH is 1 px off everywhere (1 px is 20 mm).
    backward = -constant_flow(*RAFT_FLOW)
    backward[0, 1], backward[1, 1] = 0.3, 2.0
    match_flow = constant_flow(*RAFT_FLOW) + torch.tensor([0.6, 0.8])[None, :, None, None]

    _, sections = collect(match_flow=match_flow, backward=backward)

    sliding = sections['sliding']
    for frame in FRAMES[1:]:
        skin = area_scores(sliding, frame)
        assert skin['n_pixels'] == H * 12  # camera 0's columns 0-11 only
        assert math.isclose(skin['round_trip_floor_px'], 0.3, rel_tol=1e-5)
        assert math.isclose(skin['round_trip_floor_mm'], 6.0, rel_tol=1e-5)
        assert math.isclose(skin['epe_mm'], 20.0, rel_tol=1e-5)
        assert math.isclose(skin['texel_round_trip_floor_mm'], 6.0, rel_tol=1e-5)
        # Without the forward-backward test both cameras count, half at 0.3 px and half at 2 px.
        assert math.isclose(skin['round_trip_floor_unchecked_px'], 1.15, rel_tol=1e-5)
    summary = sliding['summary']['skin']
    assert math.isclose(summary['round_trip_floor_mm'], 6.0, rel_tol=1e-5)
    assert math.isclose(summary['epe_over_round_trip_floor'], 20.0 / 6.0, rel_tol=1e-5)
    assert summary['n_pairs'] == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason='the Gaussian rasterizer needs CUDA')
def test_the_rendered_motion_and_credit_find_the_texels_that_slide():
    # The surfel plane (tests/surfel_plane.py) moves 0.03 world units right and the crop moves (5, -3) px; RAFT sees
    # that motion on the right half of the image and 0.5 px more downward motion on the left half. The texels drawn
    # on the left move 0.5 px unlike the footage there: they slide by 0.5 px * 1000 mm / 64 px at the plane's depth.
    from types import SimpleNamespace

    from match.models.gsplat_renderer.gsplat_renderer import GSplatRenderer
    import surfel_plane

    shift, crop_shift_px = (0.03, 0.0, 0.0), (5.0, -3.0)
    first = surfel_plane.plane()
    second = dict(first, xyz=first['xyz'] + torch.tensor(shift, device='cuda')[None, None, :, None, None])
    cameras = [surfel_plane.camera(), surfel_plane.camera(crop_shift_px)]
    renderer = GSplatRenderer(twoDgs=True)
    runner = SimpleNamespace(get_unwrapped_model=lambda: SimpleNamespace(gs_renderer=renderer))
    h, w = surfel_plane.H, surfel_plane.W
    ctxs = []
    for i, (gaussians, (C2W, fxfycxcy)) in enumerate(zip([first, second], cameras)):
        view = HeldOutView(CAMERAS[0], torch.zeros(3, h, w), torch.full((3, h, w), float(i)), torch.ones(1, h, w),
                           C2W[0, 0], fxfycxcy[0, 0])
        ctxs.append(FrameContext(runner=runner, frame_index=i, frame_id=FRAMES[i], batch=None, gaussians=gaussians,
                                 heldout={CAMERAS[0]: view}, fixed_view_camera=CAMERAS[0], output_frame_indices=[i]))
    fx_px = surfel_plane.FXFYCXCY[0] * w  # 64 px at Z = 1 m
    true_flow = torch.tensor([fx_px * shift[0] / surfel_plane.Z - crop_shift_px[0], -crop_shift_px[1]])
    forward = true_flow[None, :, None, None].repeat(1, 1, h, w)
    forward[:, 1, :, :w // 2] += 0.5

    def raft(first_images, second_images):
        return forward if first_images[0, 0, 0, 0] < second_images[0, 0, 0, 0] else -forward

    n_texels = first['xyz'].shape[-2]
    collector = SlidingDiagnostic([TexelRegion('skin', torch.ones(n_texels, dtype=torch.bool))], flow_estimator=raft)
    for ctx in ctxs:
        collector.add_frame(ctx)
    sliding = collector.finish()['sliding']
    texels = collector.texel_sliding()

    # Texels well inside each half (the plane's x in world units; the image centre is at x = 0).
    x = first['xyz'][0, 0, 0, :, 0].cpu()
    y = first['xyz'][0, 0, 1, :, 0].cpu()
    inside = (y.abs() < 0.25) & (texels['weight'] > 0)
    left, right = inside & (x > -0.4) & (x < -0.1), inside & (x > 0.1) & (x < 0.4)
    assert left.sum() > 100 and right.sum() > 100
    sliding_mm = 0.5 * 1000.0 / fx_px
    assert torch.allclose(texels['epe_mm'][left], torch.tensor(sliding_mm, dtype=torch.float64), atol=0.05)
    assert torch.allclose(texels['epe_mm'][right], torch.tensor(0.0, dtype=torch.float64), atol=0.05)
    # Every pixel is drawn by opaque surfels: the blending weight credited to the texels adds up to the scored pixels.
    skin = sliding['per_pair'][FRAMES[1]]['areas']['skin']
    assert math.isclose(texels['weight'].sum().item(), skin['n_pixels'], rel_tol=1e-3)
    assert math.isclose(skin['round_trip_floor_px'], 0.0, abs_tol=1e-4)


def offset(v, block, dx_px, dy_px=0.0):
    """MATCH's motion: RAFT's flow, but off by (dx, dy) px on camera v's 6-column block."""
    flow = constant_flow(*RAFT_FLOW)
    flow[v, 0, :, 6 * block:6 * (block + 1)] += dx_px
    flow[v, 1, :, 6 * block:6 * (block + 1)] += dy_px
    return flow


def test_motion_that_matches_the_flow_accumulates_no_drift():
    collector, sections = collect()

    drift = collector.texel_drift()
    assert (drift['drift_mm'] == 0).all()
    for area in AREA_TEXELS:
        assert sections['sliding']['drift']['summary'][area]['drift_mm'] == 0


def test_a_texel_off_by_the_same_amount_every_pair_drifts_by_the_sum_of_its_offsets():
    # Texel 0 (camera 0's block 0, skin) moves 0.5 px further right and 0.25 px further up than the skin every pair,
    # and texel 4 (camera 1's block 0, skin) 0.75 px less far right. 1 px is 20 mm; two pairs.
    flow = offset(0, 0, 0.5, -0.25)
    flow[1, 0, :, 0:6] -= 0.75

    collector, sections = collect(match_flow=flow)

    drift = collector.texel_drift()
    assert drift['cameras'] == CAMERAS
    assert torch.allclose(drift['drift_mm'][0, 0], torch.tensor([20.0, -10.0], dtype=torch.float64))
    assert torch.allclose(drift['drift_mm'][4, 1], torch.tensor([-30.0, 0.0], dtype=torch.float64))
    assert (drift['drift_mm'][[1, 2, 3, 5, 6, 7]] == 0).all()
    assert (drift['drift_mm'][0, 1] == 0).all() and (drift['n_pairs'][0] == torch.tensor([2, 0])).all()
    # Per texel, the size of its drift in the camera(s) that saw it.
    assert math.isclose(drift['drift_size_mm'][0], math.hypot(20.0, 10.0))
    assert math.isclose(drift['drift_size_mm'][4], 30.0)
    # Skin: texels 0, 1, 4, 5 each credited 2 pairs x 6 columns: the mean of their drift sizes.
    skin = sections['sliding']['drift']['summary']['skin']
    assert math.isclose(skin['drift_mm'], (math.hypot(20.0, 10.0) + 30.0) / 4)


def test_offsets_that_change_sign_between_pairs_cancel_in_the_drift_but_not_in_the_end_point_error():
    collector, sections = collect(match_flow=[offset(0, 0, 0.5), offset(0, 0, -0.5)])

    drift = collector.texel_drift()
    assert (drift['drift_mm'] == 0).all()
    assert math.isclose(collector.texel_sliding()['epe_mm'][0], 10.0)
    # Two steps of 10 mm in opposite directions: a random walk of those steps would be sqrt(2) * 10 mm from the start.
    assert math.isclose(drift['random_walk_mm'][0], math.sqrt(2) * 10.0)


def test_sliding_is_broken_down_by_the_size_of_the_motion_raft_sees():
    # Camera 0 sees the face move 0.5 px, camera 1 sees it move 3 px. MATCH is 1 px off in camera 0 and 2 px off in
    # camera 1, and RAFT's round trip misses by 0.1 px and 0.2 px (1 px is 20 mm). Two pairs.
    forward = constant_flow(0.5, 0.0)
    forward[1, 0] = 3.0
    backward = -forward
    backward[0, 1], backward[1, 1] = 0.1, 0.2
    match_flow = forward.clone()
    match_flow[0, 0] += 1.0
    match_flow[1, 0] += 2.0

    _, sections = collect(match_flow=match_flow, forward=forward, backward=backward)

    breakdown = sections['sliding']['motion_size']
    skin = breakdown['areas']['skin']
    assert [(b['min_px'], b['max_px']) for b in skin] == [(0, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, None)]
    small, _, large = skin[:3]
    assert math.isclose(small['epe_px'], 1.0) and math.isclose(small['epe_mm'], 20.0)
    assert math.isclose(small['round_trip_floor_px'], 0.1, rel_tol=1e-3)
    assert math.isclose(large['epe_px'], 2.0) and math.isclose(large['round_trip_floor_mm'], 4.0, rel_tol=1e-3)
    # Skin is columns 0-11 of each camera, two pairs; camera 1's 3 px motion takes columns 21-23 out of the image,
    # which is not skin.
    assert small['n_pixels'] == large['n_pixels'] == 2 * H * 12
    assert all(b['n_pixels'] == 0 and math.isnan(b['epe_px']) for b in skin[3:] + [skin[1]])
    assert 'forward flow' in breakdown['binned_by']


# The texels' places in a 4 x 4 UV grid: the masked cells in row-major order (MatchModel.uv_grid_mask).
UV_MASK = torch.tensor([[0, 1, 1, 0], [1, 1, 1, 1], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=torch.bool)


def test_uv_image_puts_each_texel_at_its_place_in_the_uv_grid():
    from match.sequence_eval.uv_maps import uv_image

    image = uv_image(torch.arange(N_TEXELS, dtype=torch.float64), UV_MASK)

    assert image.shape == (4, 4)
    assert image[0, 1] == 0 and image[0, 2] == 1 and image[1, 0] == 2 and image[2, 1] == 6 and image[3, 3] == 7
    assert torch.isnan(image[~UV_MASK]).all()


def test_the_run_writes_a_uv_heatmap_of_each_texels_sliding_and_drift(tmp_path):
    import numpy as np
    from PIL import Image

    _, sections = collect(match_flow=offset(0, 0, 0.5), out_dir=tmp_path, uv_mask=UV_MASK)

    sliding = sections['sliding']
    image = Image.open(tmp_path / sliding['heatmap_file'])
    assert image.format == 'PNG' and image.width > 400
    texels = np.load(tmp_path / sliding['texels_file'])
    assert (texels['uv_mask'] == UV_MASK.numpy()).all()
    assert np.allclose(texels['drift_mm'][0, 0], [20.0, 0.0]) and texels['drift_size_mm'][0] == 20.0
    assert texels['cameras'].tolist() == CAMERAS


def test_the_heatmap_shows_the_credit_weighted_mean_over_each_texels_uv_neighbourhood():
    from match.sequence_eval.uv_maps import uv_image

    values = torch.tensor([1.0, 3.0, 0.0, 9.0, 100.0, 0.0, 0.0, 5.0], dtype=torch.float64)
    weight = torch.tensor([1.0, 3.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0], dtype=torch.float64)

    image = uv_image(values, UV_MASK, weight=weight, neighbourhood=3)

    # The cell (0, 2) (texel 1) sees texels 0, 1 (row 0) and 3, 4, 5 (row 1); texel 4's 100 has no weight.
    assert math.isclose(image[0, 2], (1 * 1 + 3 * 3 + 9 * 1) / 5)
    # The cell (3, 3) (texel 7) sees only itself: 5; cells without a texel stay empty.
    assert math.isclose(image[3, 3], 5) and torch.isnan(image[~UV_MASK]).all()
    # Texel 6's cell (2, 1) sees texels 2-5 and 6 with weight 1 (texel 3) only.
    assert math.isclose(image[2, 1], 9)


def go_condition_run(raft_error_mm=None, **kwargs):
    """MATCH is 1 px (20 mm) off everywhere and RAFT's round trip misses by 0.3 px (6 mm), on every pixel. raft_error_mm:
    RAFT's own error as the RAFT accuracy check measured it in the same run, or None if the check didn't run."""
    backward = -constant_flow(*RAFT_FLOW)
    backward[:, 1] = 0.3
    match_flow = constant_flow(*RAFT_FLOW) + torch.tensor([0.6, 0.8])[None, :, None, None]
    measured = None if raft_error_mm is None else (lambda: {'median_mm': raft_error_mm, 'median_px': raft_error_mm / 20})
    _, sections = collect(match_flow=match_flow, backward=backward, raft_error=measured, **kwargs)
    return sections['sliding']['go_condition']


def test_the_go_condition_is_judged_against_rafts_measured_error_and_shows_the_round_trip_floor_next_to_it():
    # 20 mm is 3.3x the round-trip floor (6 mm), but only 1.33x RAFT's measured error (15 mm).
    go = go_condition_run(raft_error_mm=15.0)

    assert go['area'] == 'skin' and go['factor'] == 1.5
    assert math.isclose(go['epe_mm'], 20.0, rel_tol=1e-5)
    round_trip, measured = go['noise_floors']['round_trip'], go['noise_floors']['raft_accuracy_check']
    assert math.isclose(round_trip['noise_floor_mm'], 6.0, rel_tol=1e-5)
    assert math.isclose(round_trip['epe_over_noise_floor'], 20.0 / 6.0, rel_tol=1e-5) and round_trip['met']
    assert measured['noise_floor_mm'] == 15.0
    assert math.isclose(measured['epe_over_noise_floor'], 20.0 / 15.0) and not measured['met']
    assert go['verdict_uses'] == 'raft_accuracy_check'
    assert not go['error_condition_met']
    # Not met on the error, so the verdict rests on the heatmap, which a researcher has to judge.
    assert go['hotspot']['clear_hotspot'] is None
    assert go['go'] is None


def test_a_researchers_judgement_of_no_clear_hotspot_makes_a_failed_error_condition_a_no_go():
    judgement = 'No clear hotspot in the maps (researcher, #47)'
    go = go_condition_run(raft_error_mm=15.0, clear_hotspot=False, hotspot_judgement=judgement)

    assert not go['error_condition_met']
    assert go['hotspot']['clear_hotspot'] is False and go['hotspot']['judgement'] == judgement
    assert go['go'] is False


def test_a_researchers_judgement_of_a_clear_hotspot_is_a_go_without_the_error_condition():
    go = go_condition_run(raft_error_mm=15.0, clear_hotspot=True, hotspot_judgement='A hotspot on the cheeks')

    assert not go['error_condition_met'] and go['go'] is True


def test_judged_against_rafts_measured_error_the_go_condition_says_the_two_errors_are_scored_on_different_pixels():
    caveat = go_condition_run(raft_error_mm=15.0)['caveat']

    # The end-point error is scored under the reliability mask, RAFT's measured error under the RAFT check's exact key.
    assert 'flow_reliability_mask' in caveat and 'exact_key' in caveat
    assert go_condition_run()['caveat'] is None  # the round-trip floor is scored on the same pixels


def test_an_error_well_above_rafts_measured_error_is_a_go():
    go = go_condition_run(raft_error_mm=10.0)  # 20 mm is 2x

    assert go['noise_floors']['raft_accuracy_check']['met'] and go['error_condition_met']
    assert go['go'] is True


def test_without_the_raft_accuracy_check_the_go_condition_falls_back_on_the_round_trip_floor():
    go = go_condition_run()

    assert go['noise_floors']['raft_accuracy_check'] is None
    assert go['verdict_uses'] == 'round_trip'
    assert go['error_condition_met'] and go['go'] is True


# --- Against MATCH's motion smoothed over each texel's UV neighbourhood ------------------------------------------------
# With motion_smoothing, the end-point error is also scored with MATCH's motion averaged over each texel's n x n UV
# neighbourhood (frame_pairs.with_smoothed_motion), on the same pixels: texel-to-texel jitter that RAFT's smooth
# flow can't follow drops out.

def test_the_end_point_error_against_the_smoothed_motion_leaves_out_jitter_between_neighbouring_texels():
    from match.sequence_eval.frame_pairs import uv_smoothed
    uv_mask = torch.ones(2, 4, dtype=torch.bool)  # the 8 texels on a 2 x 4 UV grid
    rows, cols = torch.meshgrid(torch.arange(2), torch.arange(4), indexing='ij')
    checker = ((rows + cols) % 2 * 2 - 1).flatten().float()
    motion = torch.zeros(N_TEXELS, 3)
    motion[:, 0] = 0.001 + 0.0005 * checker  # 1 px of motion, give or take 0.5 px from one texel to the next
    weights = block_weights()

    def texel_motion(earlier, later, regions):
        motion_x = 1000.0 * (later.gaussians['xyz'] - earlier.gaussians['xyz'])[0, 0, 0, :, 0]
        flow = torch.zeros(len(CAMERAS), 2, H, W)
        flow[:, 0] = torch.einsum('vhwl,l->vhw', weights, motion_x)
        return AnswerKey(flow=flow, alpha=torch.ones(len(CAMERAS), 1, H, W),
                         depth_mm=torch.full((len(CAMERAS), 1, H, W), 720.0),
                         regions=torch.einsum('vhwl,rl->vrhw', weights, regions.float()))

    frames = contexts(FRAMES[:2])
    for i, ctx in enumerate(frames):
        ctx.gaussians['xyz'] = (motion * i).T[None, None, :, :, None]
    forward = constant_flow(*RAFT_FLOW)  # RAFT sees the smooth part only
    collector = SlidingDiagnostic(AREAS, motion=texel_motion,
                                  credit=lambda frame, values: torch.einsum('vkhw,vhwl->lk', values, weights),
                                  flow_estimator=lambda a, b: forward if a[0, 0, 0, 0] < b[0, 0, 0, 0] else -forward,
                                  uv_mask=uv_mask, motion_smoothing=(3,))
    for ctx in frames:
        collector.add_frame(ctx)
    sliding = collector.finish()['sliding']

    skin = area_scores(sliding, FRAMES[1])
    assert skin['epe_px'] == pytest.approx(0.5, abs=1e-4)
    smoothed_x = 1000.0 * uv_smoothed(motion.double(), uv_mask, 3, groups=[a.texels for a in AREAS])[:, 0]
    skin_texels = AREA_TEXELS['skin']
    expected_px = (smoothed_x[skin_texels] - 1.0).abs().float().quantile(0.5).item()  # equal pixel counts per texel
    assert skin['epe_px_smoothed_3'] == pytest.approx(expected_px, abs=1e-4)
    assert skin['epe_mm_smoothed_3'] == pytest.approx(expected_px * 20.0, abs=1e-3)
    assert sliding['summary']['skin']['epe_mm_smoothed_3'] == pytest.approx(expected_px * 20.0, abs=1e-3)
