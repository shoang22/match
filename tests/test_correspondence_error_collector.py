"""The sequence run's correspondence-error collector: CPU tests on synthetic texel positions.

Correspondence error is the distance between each texel's predicted position and the registered-mesh position of
the spot it is assigned to, per frame (GLOSSARY.md). The collector sees one FrameContext per source frame, whose
masked Gaussians carry the predicted positions ('xyz', metres). It gets the registered-mesh position of every
masked texel from a callable (in the run: the frame's registered mesh interpolated at each texel, see
scripts/match/eval_sequence.py), and returns the 'correspondence_error' section of metrics.json, in mm, per face area.
Run: CUDA_VISIBLE_DEVICES= conda run -n match python -m pytest -q tests/test_correspondence_error_collector.py
"""
import math

import pytest
import torch

from match.sequence_eval.context import FrameContext
from match.sequence_eval.metrics import CorrespondenceError, CorrespondenceErrorNotComputed, TexelRegion

L = 300  # masked texels
FRAMES = ['32885', '32897', '32909']
# Two disjoint face areas and texels in neither, like the template's vertex groups.
SKIN = torch.zeros(L, dtype=torch.bool)
SKIN[:200] = True
EYES = torch.zeros(L, dtype=torch.bool)
EYES[200:250] = True
AREAS = [TexelRegion('skin', SKIN), TexelRegion('eyes', EYES)]


def registered_mesh(frame_index):
    """(L, 3) registered-mesh position of every texel at a frame, in metres: a head-sized surface that moves."""
    surface = 0.1 * torch.randn(L, 3, generator=torch.Generator().manual_seed(0))
    return surface + 0.002 * frame_index


def unit_directions(seed=1):
    d = torch.randn(L, 3, generator=torch.Generator().manual_seed(seed))
    return d / d.norm(dim=1, keepdim=True)


def contexts(predicted):
    """One FrameContext per frame whose masked Gaussians put texel j at predicted[i][j], (L, 3) metres."""
    return [FrameContext(runner=None, frame_index=i, frame_id=frame, batch=None,
                         gaussians={'xyz': predicted[i].T[None, None, :, :, None]},
                         heldout={}, fixed_view_camera=None, output_frame_indices=[i])
            for i, frame in enumerate(FRAMES)]


def collect(predicted, areas=AREAS):
    collector = CorrespondenceError(registered_positions=lambda ctx: registered_mesh(ctx.frame_index), areas=areas)
    for ctx in contexts(predicted):
        collector.add_frame(ctx)
    return collector.finish()


def test_texels_on_their_registered_mesh_spot_have_zero_correspondence_error():
    predicted = [registered_mesh(i) for i in range(len(FRAMES))]

    section = collect(predicted)['correspondence_error']

    assert section['units'] == 'mm'
    assert list(section['per_frame']) == FRAMES
    for frame in FRAMES:
        assert section['per_frame'][frame] == {'skin': pytest.approx(0.0, abs=1e-4),
                                               'eyes': pytest.approx(0.0, abs=1e-4)}


def test_a_known_offset_gives_its_length_in_mm_per_area_and_texels_outside_the_areas_dont_count():
    # Frame 1: skin texels 3 mm off their spot, eye texels 5 mm, texels in no area 100 mm. Frames 0 and 2 are on it.
    offset_mm = torch.full((L,), 100.0)
    offset_mm[SKIN], offset_mm[EYES] = 3.0, 5.0
    predicted = [registered_mesh(i) for i in range(len(FRAMES))]
    predicted[1] = predicted[1] + 0.001 * offset_mm[:, None] * unit_directions()

    section = collect(predicted)['correspondence_error']

    assert section['per_frame']['32897'] == {'skin': pytest.approx(3.0, rel=1e-4), 'eyes': pytest.approx(5.0, rel=1e-4)}
    assert section['per_frame']['32909']['skin'] == pytest.approx(0.0, abs=1e-4)
    assert section['areas'] == {'skin': {'n_texels': 200}, 'eyes': {'n_texels': 50}}
    assert section['summary']['skin']['mean'] == pytest.approx(1.0, rel=1e-3)
    assert section['summary']['eyes']['worst_frames'][0] == {'frame': '32897', 'value': pytest.approx(5.0, rel=1e-4)}


def test_an_error_split_unevenly_over_an_area_reports_the_mean_over_its_texels():
    # Half the skin texels 2 mm off, the other half 6 mm: the skin error is their mean, 4 mm.
    offset_mm = torch.zeros(L)
    offset_mm[:100], offset_mm[100:200] = 2.0, 6.0
    predicted = [registered_mesh(i) + 0.001 * offset_mm[:, None] * unit_directions(seed=i)
                 for i in range(len(FRAMES))]

    per_frame = collect(predicted)['correspondence_error']['per_frame']

    assert all(per_frame[f]['skin'] == pytest.approx(4.0, rel=1e-4) for f in FRAMES)
    assert all(per_frame[f]['eyes'] == pytest.approx(0.0, abs=1e-4) for f in FRAMES)


def test_registered_positions_that_dont_match_the_masked_texels_are_refused():
    collector = CorrespondenceError(registered_positions=lambda ctx: torch.zeros(L - 1, 3), areas=AREAS)
    with pytest.raises(ValueError, match='registered-mesh positions'):
        collector.add_frame(contexts([registered_mesh(0)] * len(FRAMES))[0])


def test_without_registered_meshes_the_section_is_a_note_saying_why():
    collector = CorrespondenceErrorNotComputed('no registered meshes on disk: x/registration_vertices.zip is missing')
    for ctx in contexts([registered_mesh(i) for i in range(len(FRAMES))]):
        collector.add_frame(ctx)

    assert collector.finish() == {'correspondence_error': 'not computed: no registered meshes on disk: '
                                                          'x/registration_vertices.zip is missing'}


# --- Frame-to-frame: does the error stay put, jitter, or creep? ------------------------------------------------------
# Each texel's error vector e_t = predicted - registered (mm). A fixed e is a bias the texel carries along: its motion
# matches the registered mesh's. A changing e is motion error: |e_t - e_{t-1}| per pair, summed signed over the clip as
# drift, and split per texel into the bias (|mean e|) and the jitter about it (RMS of e - mean e).


def offset_frames(offset_mm_per_frame):
    """Predicted positions: the registered mesh plus, at frame i, offset_mm_per_frame[i] (L, 3) in mm."""
    return [registered_mesh(i) + 0.001 * offset_mm_per_frame[i] for i in range(len(FRAMES))]


def test_a_fixed_offset_is_all_bias_with_no_motion_error_jitter_or_drift():
    offset = 3.0 * unit_directions()
    section = collect(offset_frames([offset] * len(FRAMES)))['correspondence_error']

    motion = section['motion']
    assert list(motion['per_pair']) == FRAMES[1:]
    assert motion['per_pair']['32897']['previous_frame'] == '32885'
    assert motion['per_pair']['32897']['areas']['skin']['median_mm'] == pytest.approx(0.0, abs=1e-3)
    assert motion['summary']['skin']['median_mm'] == pytest.approx(0.0, abs=1e-3)
    assert section['bias_and_jitter']['skin'] == {'bias_mm': pytest.approx(3.0, rel=1e-3),
                                                  'jitter_mm': pytest.approx(0.0, abs=1e-2)}
    assert section['drift']['summary']['skin']['drift_mm'] == pytest.approx(0.0, abs=1e-3)


def test_an_offset_that_flips_each_frame_is_jitter_whose_drift_cancels():
    # +2, -2, +2 mm along one direction: each pair moves 4 mm wrong, the mean offset is 2/3 mm.
    d = unit_directions()
    section = collect(offset_frames([2.0 * d, -2.0 * d, 2.0 * d]))['correspondence_error']

    assert section['motion']['summary']['skin']['median_mm'] == pytest.approx(4.0, rel=1e-3)
    assert section['motion']['summary']['skin']['mean_mm'] == pytest.approx(4.0, rel=1e-3)
    assert section['bias_and_jitter']['skin']['bias_mm'] == pytest.approx(2.0 / 3.0, rel=1e-3)
    # RMS about the mean: sqrt(mean(|e|^2) - |mean e|^2) = sqrt(4 - 4/9)
    assert section['bias_and_jitter']['skin']['jitter_mm'] == pytest.approx((4.0 - 4.0 / 9.0) ** 0.5, rel=1e-3)
    drift = section['drift']['summary']['skin']
    assert drift['drift_mm'] == pytest.approx(0.0, abs=1e-3)  # e_last - e_first
    assert drift['random_walk_mm'] == pytest.approx((2 * 4.0 ** 2) ** 0.5, rel=1e-3)
    assert drift['drift_over_random_walk'] == pytest.approx(0.0, abs=1e-3)


def test_steady_creep_drifts_sqrt_n_pairs_times_a_random_walk():
    d = unit_directions()
    section = collect(offset_frames([0.0 * d, 1.0 * d, 2.0 * d]))['correspondence_error']

    assert section['motion']['summary']['skin']['median_mm'] == pytest.approx(1.0, rel=1e-3)
    drift = section['drift']['summary']['skin']
    assert drift['drift_mm'] == pytest.approx(2.0, rel=1e-3)
    assert drift['random_walk_mm'] == pytest.approx(2.0 ** 0.5, rel=1e-3)
    assert drift['drift_over_random_walk'] == pytest.approx(2.0 ** 0.5, rel=1e-3)
    assert section['drift']['n_pairs'] == 2
    assert 'our own' in section['drift']['metric']


def test_motion_error_is_per_area_and_texels_outside_the_areas_dont_count():
    # Skin texels move 1 mm wrong between frames 0 and 1, eye texels 5 mm, texels in no area 100 mm.
    step = torch.full((L,), 100.0)
    step[SKIN], step[EYES] = 1.0, 5.0
    d = unit_directions()
    zero = 0.0 * d
    section = collect(offset_frames([zero, step[:, None] * d, step[:, None] * d]))['correspondence_error']

    pair = section['motion']['per_pair']['32897']['areas']
    assert pair['skin']['median_mm'] == pytest.approx(1.0, rel=1e-3)
    assert pair['eyes']['median_mm'] == pytest.approx(5.0, rel=1e-3)
    assert section['motion']['per_pair']['32909']['areas']['skin']['median_mm'] == pytest.approx(0.0, abs=1e-3)


# --- In each texel's local frame: rotation-free, split along the surface and along its normal ------------------------
# With registered_frames, each texel's error is expressed in its registered-mesh triangle's frame (rows: two tangents,
# then the normal), so a fixed offset that turns with the head is not motion error, and motion error splits into
# sliding along the surface (tangential) and moving off it (normal).


def rotation_z(degrees):
    a = torch.tensor(degrees * math.pi / 180.0)
    return torch.tensor([[torch.cos(a), -torch.sin(a), 0.0], [torch.sin(a), torch.cos(a), 0.0], [0.0, 0.0, 1.0]])


def local_frames():
    """(L, 3, 3) orthonormal frame per texel, rows (tangent 1, tangent 2, normal)."""
    q, _ = torch.linalg.qr(torch.randn(L, 3, 3, generator=torch.Generator().manual_seed(2)))
    return q.transpose(1, 2)


def collect_local(offset_local_mm, rotations):
    """The head turns by rotations[i] at frame i; each texel's offset is offset_local_mm[i] (L, 3) in its frame."""
    frames = [local_frames() @ r.T for r in rotations]  # each row (a direction) turned with the head
    predicted = [registered_mesh(i) + 0.001 * torch.einsum('lij,li->lj', frames[i], offset_local_mm[i])
                 for i in range(len(FRAMES))]
    collector = CorrespondenceError(registered_positions=lambda ctx: registered_mesh(ctx.frame_index), areas=AREAS,
                                    registered_frames=lambda ctx: frames[ctx.frame_index])
    for ctx in contexts(predicted):
        collector.add_frame(ctx)
    return collector.finish()['correspondence_error']


def test_a_fixed_local_offset_carried_through_a_head_turn_is_not_motion_error():
    offset = 3.0 * unit_directions()
    section = collect_local([offset] * 3, [rotation_z(0), rotation_z(10), rotation_z(25)])

    assert section['frame'] == 'local'
    assert section['motion']['summary']['skin']['median_mm'] == pytest.approx(0.0, abs=1e-3)
    assert section['bias_and_jitter']['skin']['bias_mm'] == pytest.approx(3.0, rel=1e-3)
    assert section['bias_and_jitter']['skin']['jitter_mm'] == pytest.approx(0.0, abs=2e-2)
    assert section['drift']['summary']['skin']['drift_mm'] == pytest.approx(0.0, abs=1e-3)


def test_a_flip_along_the_normal_is_normal_motion_error_and_a_flip_along_a_tangent_is_tangential():
    turns = [rotation_z(0), rotation_z(5), rotation_z(10)]
    normal = torch.zeros(L, 3)
    normal[:, 2] = 2.0
    tangent = torch.zeros(L, 3)
    tangent[:, 0] = 2.0

    off_surface = collect_local([normal, -normal, normal], turns)['motion']['summary']['skin']
    sliding = collect_local([tangent, -tangent, tangent], turns)['motion']['summary']['skin']

    assert off_surface['normal_median_mm'] == pytest.approx(4.0, rel=1e-3)
    assert off_surface['tangential_median_mm'] == pytest.approx(0.0, abs=1e-3)
    assert sliding['tangential_median_mm'] == pytest.approx(4.0, rel=1e-3)
    assert sliding['normal_median_mm'] == pytest.approx(0.0, abs=1e-3)


def test_without_frames_the_error_is_in_world_coordinates():
    section = collect(offset_frames([3.0 * unit_directions()] * len(FRAMES)))['correspondence_error']
    assert section['frame'] == 'world'


# --- Frame steps: the same motion error between a frame and the one 2 or 3 frames back (3.75 and 2.5 fps) -----------
# Noise drawn afresh each frame is the same size at any step; error that follows the face grows with the step.


def test_an_offset_that_flips_each_frame_is_as_wrong_one_step_apart_and_right_two_steps_apart():
    d = unit_directions()
    by_step = collect(offset_frames([2.0 * d, -2.0 * d, 2.0 * d]))['correspondence_error']['motion_by_step']

    assert by_step['1']['summary']['skin']['median_mm'] == pytest.approx(4.0, rel=1e-3)
    assert list(by_step['2']['per_pair']) == ['32909']
    assert by_step['2']['per_pair']['32909']['previous_frame'] == '32885'
    assert by_step['2']['summary']['skin']['median_mm'] == pytest.approx(0.0, abs=1e-3)
    assert by_step['3']['per_pair'] == {}
    assert math.isnan(by_step['3']['summary']['skin']['median_mm'])


def test_steady_creep_grows_with_the_step_and_each_pair_records_the_registered_mesh_motion():
    d = unit_directions()
    by_step = collect(offset_frames([0.0 * d, 1.0 * d, 2.0 * d]))['correspondence_error']['motion_by_step']

    assert by_step['1']['summary']['skin']['median_mm'] == pytest.approx(1.0, rel=1e-3)
    assert by_step['2']['summary']['skin']['median_mm'] == pytest.approx(2.0, rel=1e-3)
    # registered_mesh moves every texel by 2 mm along (1, 1, 1) per frame
    step_mm = 2.0 * 3 ** 0.5
    assert by_step['1']['summary']['skin']['registered_motion_median_mm'] == pytest.approx(step_mm, rel=1e-3)
    assert by_step['2']['summary']['skin']['registered_motion_median_mm'] == pytest.approx(2 * step_mm, rel=1e-3)


# --- Which position is scored, and the split of the error itself (#99) ------------------------------------------------
# The TEMPEH part of a texel's position ('tempeh_xyz') can be scored in place of the final position, to tell the coarse
# mesh's error from what MATCH's offset adds. In the local frame the per-frame error also splits into its part along
# the surface (tangential: the texel sits on the wrong spot) and along the normal (depth).


def test_the_tempeh_part_can_be_scored_in_place_of_the_final_position_under_its_own_section():
    # The final position is on its spot; the TEMPEH part is 4 mm off it.
    final = [registered_mesh(i) for i in range(len(FRAMES))]
    ctxs = contexts(final)
    for i, ctx in enumerate(ctxs):
        ctx.gaussians['tempeh_xyz'] = (final[i] + 0.004 * unit_directions()).T[None, None, :, :, None]
    collector = CorrespondenceError(registered_positions=lambda ctx: registered_mesh(ctx.frame_index), areas=AREAS,
                                    position_key='tempeh_xyz', section='correspondence_error_tempeh')
    for ctx in ctxs:
        collector.add_frame(ctx)

    out = collector.finish()

    assert list(out) == ['correspondence_error_tempeh']
    assert out['correspondence_error_tempeh']['position'] == 'tempeh_xyz'
    assert out['correspondence_error_tempeh']['summary']['skin']['mean'] == pytest.approx(4.0, rel=1e-4)


def test_in_the_local_frame_the_error_splits_into_tangential_and_normal_per_frame_and_in_the_bias():
    offset = torch.zeros(L, 3)
    offset[:, 0], offset[:, 2] = 3.0, -4.0  # 3 mm along a tangent, 4 mm below the surface: 5 mm in all
    section = collect_local([offset] * 3, [rotation_z(0), rotation_z(10), rotation_z(25)])

    for frame in FRAMES:
        split = section['per_frame_split'][frame]['skin']
        assert split['tangential_mm'] == pytest.approx(3.0, rel=1e-3)
        assert split['normal_mm'] == pytest.approx(4.0, rel=1e-3)
        assert split['median_mm'] == pytest.approx(5.0, rel=1e-3)
    assert section['summary_split']['skin']['tangential_mm'] == pytest.approx(3.0, rel=1e-3)
    assert section['summary_split']['skin']['normal_mm'] == pytest.approx(4.0, rel=1e-3)
    assert section['bias_and_jitter']['skin']['tangential_bias_mm'] == pytest.approx(3.0, rel=1e-3)
    assert section['bias_and_jitter']['skin']['normal_bias_mm'] == pytest.approx(4.0, rel=1e-3)


def test_the_mean_distance_of_every_texel_over_the_frames_is_kept_for_paired_comparison():
    # Texel distance 2 mm on frame 0, 4 mm on frame 1, 0 on frame 2: a mean of 2 mm for every texel.
    d = unit_directions()
    collector = CorrespondenceError(registered_positions=lambda ctx: registered_mesh(ctx.frame_index), areas=AREAS)
    for ctx in contexts(offset_frames([2.0 * d, 4.0 * d, 0.0 * d])):
        collector.add_frame(ctx)

    per_texel = collector.mean_distance_per_texel()

    assert per_texel.shape == (L,)
    assert torch.allclose(per_texel, torch.full((L,), 2.0, dtype=per_texel.dtype), rtol=1e-3)
