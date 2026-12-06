"""The sliding diagnostic's 3D view: CPU tests on the synthetic calibrated capture's 12-camera rig (seam 2 of spec #47).

The collector sees one FrameContext per source frame. For each consecutive pair it runs RAFT on the 12 input
cameras' footage both ways, triangulates each texel's 3D motion from the forward flow (scene_flow_util), and compares
it with MATCH's own 3D motion of the texel, in mm. It returns metrics.json's 'sliding_3d' section and writes the
number of agreeing cameras per texel as a UV map.

The scene is the triangulation tests' plane patch (tests/test_scene_flow_triangulation.py), moving rigidly between
the two frames; the made-up RAFT returns the patch's exact dense flow, computed without the module. The rig is in
mm and MATCH works in metres, so positions and camera centres are divided by 1000 here.
"""
import numpy as np
import pytest
import torch

from match.sequence_eval.context import FrameContext
from match.sequence_eval.metrics import TexelRegion
from match.sequence_eval.sliding_3d import Sliding3D
from tests.synthetic_capture import NATIVE_HEIGHT as H, NATIVE_WIDTH as W
from tests.test_scene_flow_triangulation import (MOTION_ROTATION, MOTION_TRANSLATION, N, V, Capture, dense_flow,
                                                 on_left)
from tests.synthetic_capture import HEAD_CENTER_MM

FRAMES = ['32885', '32897']
CAMERA_IDS = [400000 + v for v in range(V)]
# Texels left of the head centre are 'skin', the others 'eyes' (the areas' names don't matter here).


def move_back(points):
    """The inverse of the patch's motion (tests/test_scene_flow_triangulation.py move)."""
    return MOTION_ROTATION.inv().apply(points - HEAD_CENTER_MM - MOTION_TRANSLATION) + HEAD_CENTER_MM


@pytest.fixture(scope='module')
def capture():
    capture = Capture()
    capture.backward = torch.tensor(np.stack([dense_flow(capture.next_rig[v], capture.rig[v], move_back)
                                              for v in range(V)]), dtype=torch.float32)
    return capture


def areas(capture):
    left = on_left(capture.points)
    return [TexelRegion('skin', left), TexelRegion('eyes', ~left)]


def in_metres(cameras):
    C2W = cameras.C2W.clone()
    C2W[:, :3, 3] /= 1000
    return C2W, cameras.fxfycxcy


def context(i, capture, xyz_m, cameras, masks=None):
    """Frame i: its texels at xyz_m (L, 3) metres, the 12 input cameras, footage filled with i (for the fake RAFT)."""
    C2W, fxfycxcy = in_metres(cameras)
    batch = {'C2W': C2W[None], 'fxfycxcy': fxfycxcy[None], 'image': torch.full((1, V, 3, H, W), float(i)),
             'mask': torch.ones(1, V, 1, H, W) if masks is None else masks[None],
             'camera': torch.tensor(CAMERA_IDS)[None], 'frame': [FRAMES[i]]}
    gaussians = {'xyz': xyz_m.T[None, None, :, :, None]}
    return FrameContext(runner=None, frame_index=i, frame_id=FRAMES[i], batch=batch, gaussians=gaussians,
                        heldout={}, fixed_view_camera=None, output_frame_indices=[i])


def collect(capture, match_motion_mm, forward=None, backward=None, visible=None, masks=None, **kwargs):
    """Runs the collector on two frames whose texels are the patch's points, moved by match_motion_mm (N, 3).

    forward, backward: RAFT's flow on the input cameras from the earlier frame to the later and back; default: the
    patch's exact dense flow. visible: (V, N) bool, which cameras see each texel; default: all.
    """
    forward = capture.flow if forward is None else forward
    backward = capture.backward if backward is None else backward
    visible = torch.ones(V, N, dtype=torch.bool) if visible is None else visible

    def fake_raft(first, second):
        assert first.shape == second.shape == (V, 3, H, W)
        return forward if first[0, 0, 0, 0] < second[0, 0, 0, 0] else backward

    def fake_visibility(frame):
        assert frame.xyz.shape == (N, 3) and frame.cameras.C2W.shape == (V, 4, 4)
        return visible

    points_m = capture.points.double() / 1000
    kwargs.setdefault('uv_mask', torch.ones(20, 20, dtype=torch.bool))  # the N = 400 texels on a 20 x 20 grid
    collector = Sliding3D(areas(capture), flow_estimator=fake_raft, visibility=fake_visibility, **kwargs)
    collector.add_frame(context(0, capture, points_m.float(), capture.cameras, masks))
    collector.add_frame(context(1, capture, (points_m + match_motion_mm.double() / 1000).float(),
                                capture.next_cameras, masks))
    return collector, collector.finish()['sliding_3d']


def pair(section, area='skin'):
    return section['per_pair'][FRAMES[1]]['areas'][area]


def test_match_motion_equal_to_the_triangulated_motion_has_zero_3d_difference(capture):
    _, section = collect(capture, capture.true_motion)

    assert section['per_pair'][FRAMES[1]]['previous_frame'] == FRAMES[0]
    for area in ('skin', 'eyes'):
        scores = pair(section, area)
        assert scores['n_texels'] == int(areas(capture)[0 if area == 'skin' else 1].texels.sum())
        assert scores['difference_mm'] == pytest.approx(0, abs=0.01)
        assert scores['match_motion_mm'] == pytest.approx(float(capture.true_motion.norm(dim=-1)[
            areas(capture)[0 if area == 'skin' else 1].texels].median()), abs=0.01)
        assert section['summary'][area]['difference_mm'] == pytest.approx(0, abs=0.01)


def test_the_3d_difference_is_matchs_extra_motion_in_mm_per_area_and_texel(capture):
    # MATCH moves the skin texels 1.5 mm further along x than the patch, and the eyes texels 3 mm further along z.
    skin = areas(capture)[0].texels
    extra = torch.where(skin[:, None], torch.tensor([1.5, 0.0, 0.0]), torch.tensor([0.0, 0.0, 3.0]))

    collector, section = collect(capture, capture.true_motion + extra)

    assert pair(section, 'skin')['difference_mm'] == pytest.approx(1.5, abs=0.01)
    assert pair(section, 'eyes')['difference_mm'] == pytest.approx(3.0, abs=0.01)
    assert pair(section, 'skin')['difference_mm_weighted'] == pytest.approx(1.5, abs=0.01)
    assert section['summary']['eyes']['difference_mm'] == pytest.approx(3.0, abs=0.01)
    assert section['summary']['eyes']['texel_difference_mm'] == pytest.approx(3.0, abs=0.01)
    texels = collector.texel_triangulation()
    assert texels['difference_mm'][skin] == pytest.approx(torch.full((int(skin.sum()),), 1.5, dtype=torch.float64),
                                                          abs=0.01)
    assert (texels['triangulated_fraction'] == 1).all()


def test_agreeing_cameras_leave_out_unseen_cameras_and_a_corrupted_one(capture):
    corrupted = 4
    forward = capture.flow.clone()
    forward[corrupted] += torch.tensor([6.0, -4.0])[:, None, None]  # off by 7 px everywhere
    backward = capture.backward.clone()
    backward[corrupted] -= torch.tensor([6.0, -4.0])[:, None, None]  # consistent with it: passes the mask
    # Texels 0-9 are seen by cameras 0 and 1 only: too few to triangulate. Texels 10-19 are not seen by camera 7.
    visible = torch.ones(V, N, dtype=torch.bool)
    visible[2:, :10] = False
    visible[7, 10:20] = False

    collector, section = collect(capture, capture.true_motion, forward=forward, backward=backward, visible=visible)

    agreeing = collector.texel_triangulation()['agreeing_cameras']
    assert (agreeing[10:20] == 10).all()
    assert (agreeing[20:] == 11).all()
    assert section['per_pair'][FRAMES[1]]['n_texels_triangulated'] == N - 10
    n_skin_seen = int(areas(capture)[0].texels[10:].sum())
    assert pair(section, 'skin')['n_texels'] == n_skin_seen
    assert pair(section, 'skin')['difference_mm'] == pytest.approx(0, abs=0.01)


def test_texels_seen_by_too_few_cameras_to_triangulate_have_no_agreeing_cameras(capture):
    # Texels 0-9 are seen by cameras 0 and 1 only: no motion is solved from them, so no camera agrees on it.
    visible = torch.ones(V, N, dtype=torch.bool)
    visible[2:, :10] = False

    collector, section = collect(capture, capture.true_motion, visible=visible)

    texels = collector.texel_triangulation()
    assert (texels['agreeing_cameras'][:10] == 0).all()
    assert (texels['triangulated_fraction'][:10] == 0).all()
    assert (texels['agreeing_cameras'][10:] == V).all()
    skin = areas(capture)[0].texels
    n_skin, n_skin_unsolved = int(skin.sum()), int(skin[:10].sum())
    assert n_skin_unsolved > 0
    assert pair(section, 'skin')['agreeing_cameras'] == pytest.approx(V * (n_skin - n_skin_unsolved) / n_skin)


def test_cameras_whose_flow_fails_the_reliability_mask_dont_take_part(capture):
    # Camera 0's backward flow doesn't bring the pixels back (forward-backward test fails), and camera 1 sees only
    # background in the later frame.
    backward = capture.backward.clone()
    backward[0] += 5.0
    masks = torch.ones(V, 1, H, W)
    masks[1] = 0.0

    collector, section = collect(capture, capture.true_motion, backward=backward, masks=masks)

    assert (collector.texel_triangulation()['agreeing_cameras'] == V - 2).all()
    assert pair(section, 'skin')['visible_cameras'] == V - 2
    assert pair(section, 'skin')['difference_mm'] == pytest.approx(0, abs=0.01)


def test_the_agreeing_cameras_are_written_as_a_uv_map(capture, tmp_path):
    visible = torch.ones(V, N, dtype=torch.bool)
    visible[3:, :20] = False  # the top row of the 20 x 20 UV grid is seen by 3 cameras

    _, section = collect(capture, capture.true_motion, visible=visible, out_dir=tmp_path)

    files = section['files']
    texels = np.load(tmp_path / files['texels'])
    assert texels['agreeing_cameras'].shape == (N,)
    assert (texels['agreeing_cameras'][:20] == 3).all() and (texels['agreeing_cameras'][20:] == V).all()
    assert texels['area_skin'].tolist() == areas(capture)[0].texels.tolist()
    assert int(texels['n_pairs']) == 1
    assert texels['uv_mask'].shape == (20, 20) and len(texels['cameras']) == V
    for name in ('agreeing_cameras_map', 'difference_map'):
        assert (tmp_path / files[name]).stat().st_size > 0


def test_next_to_the_3d_raft_check_it_reports_its_difference_over_raft_error_on_texels_triangulated_in_both(capture):
    # The real run can't triangulate texels 0-9 (seen by 2 cameras); the rendered run of the 3D RAFT check didn't
    # triangulate texels 10-19. Only texels 20 on are scored in both. RAFT's error there is 0.5 mm; the texels left
    # out have 100 mm of RAFT error (0-9) or 50 mm of extra MATCH motion (10-19), so they'd show if counted.
    visible = torch.ones(V, N, dtype=torch.bool)
    visible[2:, :10] = False
    skin = areas(capture)[0].texels
    extra = torch.where(skin[:, None], torch.tensor([1.5, 0.0, 0.0]), torch.tensor([0.0, 0.0, 3.0]))
    extra[10:20] = torch.tensor([50.0, 0.0, 0.0])
    raft_error_mm = torch.full((N,), 0.5)
    raft_error_mm[:10] = 100.0
    raft_error_mm[10:20] = float('nan')
    asked = []

    def raft_error_3d(earlier, later):
        asked.append((earlier, later))
        return raft_error_mm

    _, section = collect(capture, capture.true_motion + extra, visible=visible, raft_error_3d=raft_error_3d)

    assert asked == [(FRAMES[0], FRAMES[1])]
    like_for_like = pair(section, 'skin')['raft_check_3d']
    assert like_for_like['n_texels'] == int(skin[20:].sum())
    assert like_for_like['difference_mm'] == pytest.approx(1.5, abs=0.01)
    assert like_for_like['raft_error_mm'] == pytest.approx(0.5)
    assert like_for_like['difference_over_raft_error'] == pytest.approx(3.0, abs=0.03)
    summary = section['summary']['eyes']['raft_check_3d']
    assert summary['difference_mm'] == pytest.approx(3.0, abs=0.01)
    assert summary['raft_error_mm'] == pytest.approx(0.5)
    assert summary['difference_over_raft_error'] == pytest.approx(6.0, abs=0.06)
    assert summary['n_pairs'] == 1


def test_without_the_3d_raft_check_there_is_no_ratio(capture):
    _, section = collect(capture, capture.true_motion)

    assert pair(section)['raft_check_3d'] is None
    assert section['summary']['skin']['raft_check_3d'] is None


# --- Against MATCH's motion smoothed over each texel's UV neighbourhood ------------------------------------------------

def test_against_matchs_smoothed_motion_jitter_between_neighbouring_texels_drops_out_of_the_3d_difference(capture):
    from match.sequence_eval.frame_pairs import uv_smoothed
    from tests.test_raft_check_3d_collector import checker_motion
    uv_mask = torch.ones(20, 20, dtype=torch.bool)
    jitter = checker_motion(20, 0.5)
    match_motion = capture.true_motion + jitter  # RAFT sees the true motion; MATCH's texels jitter about it

    def raft_error_3d(earlier, later, smoothing=None):
        return torch.full((N,), 0.4 if smoothing is None else 0.1)

    _, section = collect(capture, match_motion, uv_mask=uv_mask, motion_smoothing=(3,), raft_error_3d=raft_error_3d)

    groups = [a.texels for a in areas(capture)]
    expected = (capture.true_motion.double()
                - uv_smoothed(match_motion.double(), uv_mask, 3, groups=groups)).norm(dim=1)
    skin = groups[0]
    assert pair(section)['difference_mm'] == pytest.approx(0.5, abs=1e-2)
    assert pair(section)['difference_mm_smoothed_3'] == pytest.approx(expected[skin].quantile(0.5).item(), abs=1e-2)
    like = pair(section)['raft_check_3d_smoothed']['3']
    assert like['raft_error_mm'] == pytest.approx(0.1)
    assert like['difference_mm'] == pytest.approx(pair(section)['difference_mm_smoothed_3'], abs=1e-6)
    summary = section['summary']['skin']['raft_check_3d_smoothed']['3']
    assert summary['difference_over_raft_error'] == pytest.approx(like['difference_mm'] / 0.1, rel=1e-6)
    assert section['summary']['skin']['raft_check_3d']['raft_error_mm'] == pytest.approx(0.4)
