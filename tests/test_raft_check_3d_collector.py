"""The 3D RAFT accuracy check (#64): RAFT's flow on MATCH's rendered input views, triangulated per texel as the
sliding diagnostic's 3D view does it, against each texel's exact 3D motion.

The collector sees one FrameContext per source frame. It renders MATCH's texels from the frame's input cameras, runs
RAFT on the rendered views of pairs of frames 1, 2, ... apart, triangulates each texel's motion from that flow and
scores it against the texel's exact motion X_t - X_{t-s}, in mm. RAFT is made up here.

The seam test renders the surfel plane (tests/surfel_plane.py) with the real renderer from three cameras side by
side; the CPU tests use the triangulation tests' 12-camera rig (tests/test_scene_flow_triangulation.py) with a
made-up render.
"""
import math
from types import SimpleNamespace

import pytest
import torch

from match.sequence_eval.context import FrameContext
from match.sequence_eval.flow_check_3d import RaftAccuracyCheck3D
from match.sequence_eval.metrics import TexelRegion

FRAMES = ['32885', '32897', '32909', '32921']


def input_context(i, gaussians, C2W, fxfycxcy, height, width, camera_ids, runner=None):
    """Frame i with its texels `gaussians` (1, 1, C, L, 1) and input cameras C2W (V, 4, 4), fxfycxcy (V, 4)."""
    V = len(camera_ids)
    batch = {'C2W': C2W[None], 'fxfycxcy': fxfycxcy[None], 'image': torch.zeros(1, V, 3, height, width),
             'mask': torch.ones(1, V, 1, height, width), 'camera': torch.tensor(camera_ids)[None],
             'frame': [FRAMES[i]]}
    return FrameContext(runner=runner, frame_index=i, frame_id=FRAMES[i], batch=batch, gaussians=gaussians,
                        heldout={}, fixed_view_camera=None, output_frame_indices=[i])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='the Gaussian rasterizer needs CUDA')
def test_on_the_surfel_plane_exact_flow_scores_zero_and_texels_seen_by_fewer_than_3_cameras_are_left_out():
    from match.models.gsplat_renderer.gsplat_renderer import GSplatRenderer
    import surfel_plane

    # Three cameras 0.2 m apart along x look down +z at the plane at Z = 1 m. Each sees |x - its centre| < 0.5, so
    # texels with |x| < 0.3 are seen by all three, and those with x > 0.3 or x < -0.3 by two only.
    centres = (-0.2, 0.0, 0.2)
    camera_ids = [400000 + v for v in range(len(centres))]
    shift, crop_shift_px = (0.03, 0.0, 0.0), (2.0, -1.0)
    first = surfel_plane.plane(colour=(0.2, 0.5, 0.8))
    second = dict(first, rgb=torch.full_like(first['rgb'], 0.6),  # a colour per frame tells the fake RAFT the way
                  xyz=first['xyz'] + torch.tensor(shift, device='cuda')[None, None, :, None, None])
    C2W = torch.eye(4).repeat(len(centres), 1, 1)
    C2W[:, 0, 3] = torch.tensor(centres)
    fxfycxcy = [surfel_plane.camera(crop)[1][0, 0].cpu().expand(len(centres), 4)
                for crop in ((0.0, 0.0), crop_shift_px)]
    fx_px, fy_px = surfel_plane.FXFYCXCY[0] * surfel_plane.W, surfel_plane.FXFYCXCY[1] * surfel_plane.H
    # Every camera sees the plane move fx * 0.03 / Z = 1.92 px right; the crop moving (2, -1) px moves it by (-2, 1).
    exact = torch.tensor([fx_px * shift[0] / surfel_plane.Z - crop_shift_px[0],
                          fy_px * shift[1] / surfel_plane.Z - crop_shift_px[1]])

    def exact_flow(first_images, second_images):
        forward = first_images[0, 0].mean() < second_images[0, 0].mean()
        flow = exact if forward else -exact
        return flow[None, :, None, None].expand(len(centres), 2, surfel_plane.H, surfel_plane.W).clone()

    x, y = first['xyz'][0, 0, 0, :, 0].cpu(), first['xyz'][0, 0, 1, :, 0].cpu()
    # Seen by all three cameras, a few pixels inside every image in both frames; and seen by two only.
    middle = (x.abs() < 0.2) & (y.abs() < 0.3)
    sides = x.abs() > 0.35
    areas = [TexelRegion('skin', middle), TexelRegion('ears', sides)]
    runner = SimpleNamespace(get_unwrapped_model=lambda: SimpleNamespace(gs_renderer=GSplatRenderer(twoDgs=True)))
    collector = RaftAccuracyCheck3D(areas, frame_steps=(1,), flow_estimator=exact_flow)
    for i, gaussians in enumerate([first, second]):
        collector.add_frame(input_context(i, gaussians, C2W, fxfycxcy[i], surfel_plane.H, surfel_plane.W,
                                          camera_ids, runner))
    check = collector.finish()['raft_check_3d']

    skin = check['steps']['1']['per_pair'][FRAMES[1]]['areas']['skin']
    assert skin['n_texels'] == int(middle.sum())
    assert skin['error_mm'] == pytest.approx(0, abs=1e-3)
    assert skin['exact_motion_mm'] == pytest.approx(30.0, rel=1e-4)
    assert skin['agreeing_cameras'] == 3
    ears = check['steps']['1']['per_pair'][FRAMES[1]]['areas']['ears']
    assert ears['n_texels'] == 0 and math.isnan(ears['error_mm'])
    assert ears['agreeing_cameras'] == 0
    assert check['steps']['1']['summary']['skin']['error_mm'] == pytest.approx(0, abs=1e-3)


# The CPU tests: the triangulation tests' 12-camera rig in metres, its plane patch as the texels.

@pytest.fixture(scope='module')
def capture():
    from tests.test_scene_flow_triangulation import Capture
    return Capture()


def rig_areas(capture):
    from tests.test_scene_flow_triangulation import on_left
    left = on_left(capture.points)
    return [TexelRegion('skin', left), TexelRegion('eyes', ~left)]


def collect_on_rig(capture, motion_per_frame_mm, n_frames, flow=None, visible=None, **kwargs):
    """Runs the collector on n_frames frames whose texels, the patch's points, move by motion_per_frame_mm (N, 3)
    per frame, seen by the rig's 12 cameras (the same calibration every frame).

    The made-up render draws frame i as images filled with i, opaque everywhere, and the cameras see the texels as
    `visible` (V, N) says (default: all). The made-up RAFT returns `flow` (V, 2, H, W) forward and -flow backward
    (default: zero, as if the rendered video stood still).
    """
    from tests.synthetic_capture import NATIVE_HEIGHT as H, NATIVE_WIDTH as W
    from tests.test_scene_flow_triangulation import N, V
    from tests.test_sliding_3d_collector import CAMERA_IDS, in_metres

    flow = torch.zeros(V, 2, H, W) if flow is None else flow
    visible = torch.ones(V, N, dtype=torch.bool) if visible is None else visible

    def fake_render(gaussians, frame):
        assert frame.xyz.shape == (N, 3)
        i = FRAMES.index(frame.frame_id)
        return SimpleNamespace(images=torch.full((V, 3, H, W), float(i)), alpha=torch.ones(V, 1, H, W),
                               visible=visible)

    def fake_raft(first, second):
        return flow if first[0, 0, 0, 0] < second[0, 0, 0, 0] else -flow

    C2W, fxfycxcy = in_metres(capture.cameras)
    collector = RaftAccuracyCheck3D(rig_areas(capture), render=fake_render, flow_estimator=fake_raft, **kwargs)
    for i in range(n_frames):
        xyz_m = (capture.points.double() + i * motion_per_frame_mm.double()) / 1000
        collector.add_frame(input_context(i, {'xyz': xyz_m.float().T[None, None, :, :, None]}, C2W, fxfycxcy, H, W,
                                          CAMERA_IDS))
    return collector


def test_pairs_1_2_and_3_frames_apart_score_the_exact_motion_over_that_many_frames(capture):
    # The rendered video stands still, so RAFT's triangulated motion is zero; MATCH's texels move 1 mm along x per
    # frame, so the error is the frame step in mm.
    check = collect_on_rig(capture, torch.tensor([1.0, 0.0, 0.0]).expand(len(capture.points), 3),
                           n_frames=4, capture_fps=90)
    section = check.finish()['raft_check_3d']

    assert list(section['steps']) == ['1', '2', '3']
    for step in (1, 2, 3):
        result = section['steps'][str(step)]
        assert list(result['per_pair']) == FRAMES[step:4]
        assert [p['previous_frame'] for p in result['per_pair'].values()] == FRAMES[:4 - step]
        assert result['fps'] == pytest.approx(90 / (12 * step))
        for area in ('skin', 'eyes'):
            pair = result['per_pair'][FRAMES[3]]['areas'][area]
            assert pair['error_mm'] == pytest.approx(step, abs=1e-3)
            assert pair['exact_motion_mm'] == pytest.approx(step, abs=1e-3)
            assert pair['agreeing_cameras'] == 12
            assert result['summary'][area]['error_mm'] == pytest.approx(step, abs=1e-3)
            assert result['summary'][area]['n_pairs'] == 4 - step
    assert section['cameras'] == [str(c) for c in range(400000, 400012)]


def test_the_per_texel_error_of_consecutive_frames_is_nan_where_fewer_than_3_cameras_agree(capture):
    # Texels 0-9 are seen by cameras 0 and 1 only. MATCH's texels move 1 mm per frame; the rendered video stands still.
    from tests.test_scene_flow_triangulation import N, V
    visible = torch.ones(V, N, dtype=torch.bool)
    visible[2:, :10] = False

    check = collect_on_rig(capture, torch.tensor([1.0, 0.0, 0.0]).expand(N, 3), n_frames=3, visible=visible,
                           frame_steps=(1, 2))

    error = check.texel_error(FRAMES[1], FRAMES[2])
    assert error.shape == (N,)
    assert error[:10].isnan().all()
    assert error[10:] == pytest.approx(torch.ones(N - 10), abs=1e-3)
    assert check.texel_error(FRAMES[0], FRAMES[2]) is None  # 2 frames apart: not a pair of the 3D view
    assert check.texel_error(FRAMES[2], FRAMES[3]) is None  # not scored
    skin = check.finish()['raft_check_3d']['steps']['1']['per_pair'][FRAMES[2]]['areas']['skin']
    assert skin['n_texels'] == int(rig_areas(capture)[0].texels[10:].sum())


# --- Against MATCH's motion smoothed over each texel's UV neighbourhood ------------------------------------------------

def checker_motion(n, amplitude_mm):
    """(n * n, 3) x motion of +amplitude and -amplitude alternating between neighbours of an n x n UV grid."""
    rows, cols = torch.meshgrid(torch.arange(n), torch.arange(n), indexing='ij')
    motion = torch.zeros(n * n, 3)
    motion[:, 0] = amplitude_mm * ((rows + cols) % 2 * 2 - 1).flatten()
    return motion


def test_against_the_smoothed_exact_motion_jitter_between_neighbouring_texels_is_not_rafts_error(capture):
    # MATCH's texels jitter +-0.5 mm between UV neighbours and otherwise stand still; the rendered video stands still
    # to RAFT. Against the exact motion all of the jitter is "RAFT's error"; against the smoothed motion little is.
    from match.sequence_eval.frame_pairs import uv_smoothed
    from tests.test_scene_flow_triangulation import N
    uv_mask = torch.ones(20, 20, dtype=torch.bool)
    jitter = checker_motion(20, 0.5)
    assert N == 400

    check = collect_on_rig(capture, jitter, n_frames=2, frame_steps=(1,), motion_smoothing=(3,), uv_mask=uv_mask)
    section = check.finish()['raft_check_3d']

    areas = rig_areas(capture)
    smoothed = uv_smoothed(jitter.double(), uv_mask, 3, groups=[a.texels for a in areas])
    skin = areas[0].texels
    pair = section['steps']['1']['per_pair'][FRAMES[1]]['areas']['skin']
    assert pair['error_mm'] == pytest.approx(0.5, abs=1e-3)
    assert pair['error_mm_smoothed_3'] == pytest.approx(smoothed[skin].norm(dim=1).quantile(0.5).item(), abs=1e-3)
    assert pair['removed_motion_mm_3'] == pytest.approx(
        (jitter.double() - smoothed)[skin].norm(dim=1).quantile(0.5).item(), abs=1e-3)
    assert section['steps']['1']['summary']['skin']['error_mm_smoothed_3'] == pytest.approx(
        pair['error_mm_smoothed_3'], abs=1e-6)
    texel = check.texel_error(FRAMES[0], FRAMES[1], smoothing=3)
    assert texel == pytest.approx(smoothed.norm(dim=1).float(), abs=1e-3)
    assert check.texel_error(FRAMES[0], FRAMES[1], smoothing=5) is None  # not scored
