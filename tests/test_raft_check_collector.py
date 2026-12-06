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
from match.sequence_eval.flow_check import RaftAccuracyCheck
from match.sequence_eval.frame_pairs import AnswerKey
from match.sequence_eval.metrics import TexelRegion

H, W = 40, 48
CAMERAS = ['402040', '401905']
FRAMES = ['32885', '32897', '32909']
FXFYCXCY = torch.tensor([1.5, 1.8, 0.5, 0.5])  # fx = 1.5 * W = 72 px
# Four face areas over 12 texels; the made-up answer keys below give each pixel's area directly.
AREAS = [TexelRegion(name, torch.arange(12) // 3 == i) for i, name in enumerate(['skin', 'eyes', 'mouth', 'ears'])]
MASK = 'motion_edges'


def smooth_flow():
    """(V, 2, H, W) flow of a few pixels that changes by 0.01 px per pixel: no motion edges."""
    y, x = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing='ij')
    flow = torch.stack([2.0 + 0.01 * x, -1.0 + 0.01 * y])
    return flow[None].repeat(len(CAMERAS), 1, 1, 1)


def all_skin():
    regions = torch.zeros(len(CAMERAS), len(AREAS), H, W)
    regions[:, 0] = 1.0
    return regions


def answer_key(flow=None, alpha=None, depth_mm=1000.0, regions=None):
    """An answer key for every pair: opaque skin everywhere at depth_mm unless alpha / regions say otherwise."""
    V = len(CAMERAS)
    return AnswerKey(
        flow=smooth_flow() if flow is None else flow,
        alpha=torch.ones(V, 1, H, W) if alpha is None else alpha,
        depth_mm=torch.full((V, 1, H, W), depth_mm),
        regions=all_skin() if regions is None else regions,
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


def backward(key):
    """The answer key from the later frame back to the earlier one: the motion reversed, nothing hidden."""
    return key._replace(flow=-key.flow)


def collect(key, estimated_flow, frames=FRAMES, backward_key=None, **kwargs):
    """Runs the collector with the answer key `key` and the flow `estimated_flow` (V, 2, H, W) for every pair.

    backward_key: the key from the later frame back to the earlier one; default: `backward(key)`.
    """
    return run(key, estimated_flow, frames, backward_key, **kwargs).finish()


def run(key, estimated_flow, frames=FRAMES, backward_key=None, **kwargs):
    """The collector after `collect`'s frames, before finish()."""
    def fake_answer_key(earlier, later, regions):
        assert regions.shape == (len(AREAS), AREAS[0].texels.numel())
        if int(earlier.frame_id) > int(later.frame_id):
            return backward(key) if backward_key is None else backward_key
        return key

    def fake_flow_estimator(first, second):
        assert first.shape == second.shape == (len(CAMERAS), 3, H, W)
        return estimated_flow

    kwargs.setdefault('flow_estimator', fake_flow_estimator)
    kwargs.setdefault('frame_steps', (1,))
    collector = RaftAccuracyCheck(AREAS, answer_key=fake_answer_key, **kwargs)
    for ctx in contexts(frames):
        collector.add_frame(ctx)
    return collector


def scores(check, frame, area='skin', step=1, mask=MASK):
    """The scores of one area in the pair ending at `frame`."""
    return check['steps'][str(step)]['per_pair'][frame]['masks'][mask][area]


def test_flow_equal_to_the_answer_key_scores_zero_and_passes():
    key = answer_key()

    sections = collect(key, key.flow.clone())

    assert list(sections) == ['raft_check']
    check = sections['raft_check']
    per_pair = check['steps']['1']['per_pair']
    assert list(per_pair) == FRAMES[1:]
    for previous, frame in zip(FRAMES, FRAMES[1:]):
        assert per_pair[frame]['previous_frame'] == previous
        skin = scores(check, frame)
        assert skin['median_px'] == 0 and skin['median_mm'] == 0
        assert skin['n_pixels'] == len(CAMERAS) * H * W
        assert sorted(skin['per_camera']) == sorted(CAMERAS)
    assert check['gate']['median_px'] == 0 and check['gate']['median_mm'] == 0
    assert check['gate']['threshold_mm'] == 1.0
    assert check['pass'] is True


def test_errors_convert_to_mm_with_the_rendered_depth_and_fail_above_the_threshold():
    key = answer_key(depth_mm=900.0)
    off_by_5_px = key.flow + torch.tensor([3.0, 4.0])[None, :, None, None]

    check = collect(key, off_by_5_px)['raft_check']

    # 5 px at 900 mm depth with fx = 1.5 * 48 = 72 px is 5 * 900 / 72 = 62.5 mm.
    for frame in FRAMES[1:]:
        skin = scores(check, frame)
        assert math.isclose(skin['median_px'], 5.0, rel_tol=1e-5)
        assert math.isclose(skin['median_mm'], 62.5, rel_tol=1e-5)
        for camera in CAMERAS:
            assert math.isclose(skin['per_camera'][camera]['median_mm'], 62.5, rel_tol=1e-5)
    assert math.isclose(check['gate']['median_mm'], 62.5, rel_tol=1e-5)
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

    skin = scores(collect(key, wrong_in_band)['raft_check'], FRAMES[1])

    assert skin['median_px'] == 0 and skin['median_mm'] == 0
    assert skin['n_pixels'] == len(CAMERAS) * H * (W - 10)


def test_pixels_near_a_motion_edge_are_not_scored():
    # The left half stands still, the right half moves 8 px right: RAFT blurs the jump over a few pixels.
    flow = torch.zeros(len(CAMERAS), 2, H, W)
    flow[:, 0, :, W // 2:] = 8.0
    key = answer_key(flow=flow)
    blurred = flow.clone()
    blurred[:, 0, :, W // 2 - 2:W // 2 + 2] = 4.0

    check = collect(key, blurred)['raft_check']

    for mask in ['motion_edges', 'exact_key']:
        skin = scores(check, FRAMES[1], mask=mask)
        assert skin['median_px'] == 0 and skin['median_mm'] == 0
        assert 0 < skin['n_pixels'] < len(CAMERAS) * H * (W - 4)
        assert check['masks'][mask]['motion_edge_radius_px'] >= 2


def test_the_exact_key_mask_leaves_out_texels_hidden_or_out_of_view_in_the_later_frame():
    # Everything moves 2 px right, but in the later frame columns 20-29 show another surface, which came from
    # 5 px further left: the texels of earlier columns 18-27 are hidden there. Those of columns 46 and 47 leave the
    # image. RAFT is 20 px off on all of them.
    flow = torch.zeros(len(CAMERAS), 2, H, W)
    flow[:, 0] = 2.0
    key = answer_key(flow=flow)
    reverse = backward(key)
    reverse.flow[:, 0, :, 20:30] = -5.0
    hidden = torch.zeros(W, dtype=torch.bool)
    hidden[18:28] = hidden[46:] = True
    estimated = flow.clone()
    estimated[:, 0, :, hidden] += 20.0

    check = collect(key, estimated, backward_key=reverse)['raft_check']

    exact = scores(check, FRAMES[1], mask='exact_key')
    assert exact['median_px'] == 0
    assert exact['n_pixels'] == len(CAMERAS) * H * (W - 12)
    assert scores(check, FRAMES[1], mask='near_opaque')['n_pixels'] == len(CAMERAS) * H * W
    assert check['gate']['mask'] == 'exact_key' and check['gate']['median_px'] == 0


def test_the_exact_key_mask_keeps_smoothly_deforming_skin_that_ruders_test_flags():
    # Skin stretching and compressing in bands 8 px wide: the flow rises and falls by 0.15 px per pixel between
    # -0.6 and 0.6 px. Ruder's test flags a gradient above about 0.1 px per px at that motion; there is no jump.
    x = torch.arange(W, dtype=torch.float32)
    u = 0.6 - 0.15 * (((x + 4) % 16) - 8).abs()  # 0 at both sides of the image: no texel leaves it
    flow = torch.zeros(len(CAMERAS), 2, H, W)
    flow[:, 0] = u
    key = answer_key(flow=flow)

    check = collect(key, flow.clone())['raft_check']

    assert scores(check, FRAMES[1], mask='motion_edges')['n_pixels'] == 0
    assert scores(check, FRAMES[1], mask='exact_key')['n_pixels'] == len(CAMERAS) * H * W


def test_each_face_area_is_scored_on_its_own_pixels():
    # Rows by area: skin on the top half, then eyes, mouth and ears on a quarter, an eighth and an eighth each
    # (camera 0); camera 1 is all skin. RAFT is off by a different amount on each area.
    regions = all_skin()
    rows = {'skin': (0, 20), 'eyes': (20, 30), 'mouth': (30, 35), 'ears': (35, 40)}
    errors_px = {'skin': 0.5, 'eyes': 2.0, 'mouth': 6.0, 'ears': 1.0}
    estimated = smooth_flow()
    for a, (area, (top, bottom)) in enumerate(rows.items()):
        regions[0, :, top:bottom] = 0.0
        regions[0, a, top:bottom] = 0.8
        estimated[0, 0, top:bottom] += errors_px[area]
    estimated[1, 0, :, :W // 2] += 4.0  # camera 1: half of its skin is 4 px off
    key = answer_key(regions=regions, depth_mm=720.0)  # 1 px is 10 mm

    check = collect(key, estimated)['raft_check']

    for area in ['eyes', 'mouth', 'ears']:
        top, bottom = rows[area]
        got = scores(check, FRAMES[1], area)
        assert got['n_pixels'] == (bottom - top) * W
        assert math.isclose(got['median_px'], errors_px[area], rel_tol=1e-4)
        assert math.isclose(got['median_mm'], 10 * errors_px[area], rel_tol=1e-4)
    # Skin pools both cameras: 20 rows at 0.5 px from camera 0, and half of camera 1 at 0 px, half at 4 px.
    # Of 2880 pixels, 960 are 0 px, 960 are 0.5 px and 960 are 4 px: the median is 0.5 px.
    skin = scores(check, FRAMES[1])
    assert skin['n_pixels'] == 20 * W + H * W
    assert math.isclose(skin['median_px'], 0.5, rel_tol=1e-4)
    assert math.isclose(skin['per_camera'][CAMERAS[0]]['median_px'], 0.5, rel_tol=1e-4)
    assert check['steps']['1']['per_pair'][FRAMES[1]]['n_opaque']['mouth'] == 5 * W
    assert check['areas'] == {area.name: 3 for area in AREAS}
    assert 'skin' in check['lips']


def test_the_gate_is_the_median_over_pairs_and_counts_the_opaque_area_before_masks():
    key = answer_key(depth_mm=720.0)  # 1 px is 10 mm
    flows = iter([key.flow + 1.0 / 2 ** 0.5, key.flow + 3.0 / 2 ** 0.5])  # 1 px off, then 3 px off

    sections = collect(key, None, flow_estimator=lambda first, second: next(flows))

    check = sections['raft_check']
    assert math.isclose(check['gate']['median_px'], 2.0, rel_tol=1e-5)  # the mean of the middle two
    assert math.isclose(check['gate']['median_mm'], 20.0, rel_tol=1e-5)
    assert math.isclose(check['steps']['1']['summary'][MASK]['skin']['median_mm'], 20.0, rel_tol=1e-5)
    assert check['steps']['1']['per_pair'][FRAMES[1]]['n_opaque']['skin'] == len(CAMERAS) * H * W
    assert check['gate']['area'] == 'skin' and check['gate']['frame_step'] == 1


def test_the_gate_can_be_read_before_the_run_finishes():
    # The sliding diagnostic of the same run judges its go condition against this number (RAFT's measured error).
    key = answer_key(depth_mm=720.0)  # 1 px is 10 mm
    flows = iter([key.flow + 1.0 / 2 ** 0.5, key.flow + 3.0 / 2 ** 0.5])

    gate = run(key, None, flow_estimator=lambda first, second: next(flows)).gate()

    assert math.isclose(gate['median_px'], 2.0, rel_tol=1e-5) and math.isclose(gate['median_mm'], 20.0, rel_tol=1e-5)
    assert gate['area'] == 'skin' and gate['mask'] == 'exact_key'


def test_skipping_frames_scores_pairs_two_and_three_frames_apart_at_lower_frame_rates():
    frames = ['32885', '32897', '32909', '32921', '32933']  # every 12th frame ID of the 90 fps capture: 7.5 fps
    key = answer_key(depth_mm=720.0)  # 1 px is 10 mm
    pairs_scored = []

    def fake_answer_key(earlier, later, regions):
        if int(earlier.frame_id) > int(later.frame_id):
            return backward(key)
        pairs_scored.append((earlier.frame_id, later.frame_id))
        return key

    def off_by_the_frame_gap(first, second):  # RAFT 1 px further off for each frame skipped
        step = frames.index(pairs_scored[-1][1]) - frames.index(pairs_scored[-1][0])
        return key.flow + torch.tensor([float(step), 0.0])[None, :, None, None]

    collector = RaftAccuracyCheck(AREAS, frame_steps=(1, 2, 3), answer_key=fake_answer_key,
                                  flow_estimator=off_by_the_frame_gap)
    for ctx in contexts(frames):
        collector.add_frame(ctx)
    check = collector.finish()['raft_check']

    assert sorted(check['steps']) == ['1', '2', '3']
    for step, fps in [(1, 7.5), (2, 3.75), (3, 2.5)]:
        per_pair = check['steps'][str(step)]['per_pair']
        assert list(per_pair) == frames[step:]
        assert [p['previous_frame'] for p in per_pair.values()] == frames[:-step]
        assert math.isclose(check['steps'][str(step)]['fps'], fps)
        assert math.isclose(check['steps'][str(step)]['summary'][MASK]['skin']['median_mm'], 10.0 * step,
                            rel_tol=1e-5)
    assert len(pairs_scored) == 4 + 3 + 2
    assert math.isclose(check['gate']['median_mm'], 10.0, rel_tol=1e-5)  # the gate is at the segment's frame rate


def test_errors_are_broken_down_by_the_size_of_the_true_motion_pooled_over_pairs():
    # Camera 0's texels move 0.5 px, camera 1's move 5 px. RAFT is 0.1 px off on camera 0 in both pairs, and on
    # camera 1 2 px off in the first pair and 4 px off in the second.
    flow = torch.zeros(len(CAMERAS), 2, H, W)
    flow[0, 0], flow[1, 1] = 0.5, 5.0
    key = answer_key(flow=flow, depth_mm=720.0)  # 1 px is 10 mm
    flows = iter([flow + torch.tensor([[0.1, 0.0], [2.0, 0.0]])[:, :, None, None],
                  flow + torch.tensor([[0.1, 0.0], [4.0, 0.0]])[:, :, None, None]])

    check = collect(key, None, flow_estimator=lambda first, second: next(flows))['raft_check']

    bins = check['steps']['1']['motion_size'][MASK]['skin']
    assert [(b['min_px'], b['max_px']) for b in bins] == [(0, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, None)]
    slow, fast = bins[0], bins[3]
    assert slow['n_pixels'] == slow['n_opaque'] == 2 * H * W
    assert math.isclose(slow['median_px'], 0.1, rel_tol=1e-3)
    assert fast['n_pixels'] == fast['n_opaque'] == 2 * H * W
    assert math.isclose(fast['median_px'], 3.0, rel_tol=1e-3)  # half the pixels at 2 px, half at 4 px
    assert math.isclose(fast['median_mm'], 30.0, rel_tol=1e-3)
    for empty in bins[1:3] + bins[4:]:
        assert empty['n_pixels'] == empty['n_opaque'] == 0 and math.isnan(empty['median_px'])
    assert check['steps']['1']['motion_size'][MASK]['eyes'][0]['n_pixels'] == 0


def test_a_single_frame_has_no_pairs_and_does_not_pass():
    key = answer_key()

    check = collect(key, key.flow, frames=FRAMES[:1])['raft_check']

    assert check['steps']['1']['per_pair'] == {}
    assert math.isnan(check['gate']['median_mm'])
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

    everything = TexelRegion('skin', torch.ones(first['xyz'].shape[-2], dtype=torch.bool))
    collector = RaftAccuracyCheck([everything], frame_steps=(1,), flow_estimator=lambda a, b: one_px_off)
    for ctx in ctxs:
        collector.add_frame(ctx)
    pair = scores(collector.finish()['raft_check'], FRAMES[1])

    assert pair['n_pixels'] == surfel_plane.H * surfel_plane.W
    assert math.isclose(pair['median_px'], 1.0, abs_tol=1e-3)
    assert math.isclose(pair['median_mm'], 1000.0 / fx_px, rel_tol=1e-3)  # 1 px at 1 m depth


# --- Against MATCH's motion smoothed over each texel's UV neighbourhood ------------------------------------------------
# RAFT's flow is smooth, so motion that alternates between neighbouring texels (MATCH's texel-level jitter) counts as
# RAFT's error. With motion_smoothing, the check also scores RAFT against the answer key of the motion averaged over
# each texel's n x n UV neighbourhood (frame_pairs.with_smoothed_motion), on the gate's pixels.

UV_MASK_12 = torch.ones(3, 4, dtype=torch.bool)  # the 12 texels on a 3 x 4 UV grid
PX_PER_M = 1000.0


def texel_columns():
    """(W,) the texel drawing each column: 12 blocks of 4 columns."""
    return torch.arange(W) // 4


def motion_key(earlier, later, regions):
    """The answer key of the texels' x motion: each pixel moves PX_PER_M px per metre its texel moves."""
    motion_x = (later.gaussians['xyz'] - earlier.gaussians['xyz'])[0, 0, 0, :, 0]
    if int(earlier.frame_id) > int(later.frame_id):
        motion_x = -(earlier.gaussians['xyz'] - later.gaussians['xyz'])[0, 0, 0, :, 0]
    flow = torch.zeros(len(CAMERAS), 2, H, W)
    flow[:, 0] = PX_PER_M * motion_x[texel_columns()][None, None, :]
    return answer_key(flow=flow)


def test_rafts_error_against_the_smoothed_motion_leaves_out_jitter_between_neighbouring_texels():
    from match.sequence_eval.frame_pairs import uv_smoothed
    rows, cols = torch.meshgrid(torch.arange(3), torch.arange(4), indexing='ij')
    checker = ((rows + cols) % 2 * 2 - 1).flatten().float()
    motion = torch.zeros(12, 3)
    # 3 px of motion, give or take 0.3 px from one texel to the next (under the exact-key mask's 1 px/px jumps)
    motion[:, 0] = 0.003 + 0.0003 * checker
    xyz = [torch.zeros(12, 3), motion]
    frames = contexts(FRAMES[:2])
    for i, ctx in enumerate(frames):
        ctx.gaussians['xyz'] = xyz[i].T[None, None, :, :, None]
    raft = torch.zeros(len(CAMERAS), 2, H, W)
    raft[:, 0] = 3.0  # RAFT sees the smooth part only

    collector = RaftAccuracyCheck(AREAS, answer_key=motion_key, flow_estimator=lambda a, b: raft, frame_steps=(1,),
                                  motion_smoothing=(3,), uv_mask=UV_MASK_12)
    for ctx in frames:
        collector.add_frame(ctx)
    check = collector.finish()['raft_check']

    raw = scores(check, FRAMES[1], mask='exact_key')
    assert raw['median_px'] == pytest.approx(0.3, abs=1e-4)
    smoothed_x = PX_PER_M * uv_smoothed(motion.double(), UV_MASK_12, 3, groups=[a.texels for a in AREAS])[:, 0]
    expected = (smoothed_x[texel_columns()] - 3.0).abs().float().quantile(0.5).item()
    smoothed = check['steps']['1']['per_pair'][FRAMES[1]]['smoothed']['3']['skin']
    assert smoothed['median_px'] == pytest.approx(expected, abs=1e-4)
    assert smoothed['median_px'] < 0.15
    assert smoothed['median_mm'] == pytest.approx(expected * 1000.0 / 72, abs=1e-3)
    assert check['steps']['1']['smoothed_summary']['3']['skin']['median_px'] == pytest.approx(expected, abs=1e-4)
    assert check['gate']['smoothed']['3'] == pytest.approx(expected * 1000.0 / 72, abs=1e-3)
