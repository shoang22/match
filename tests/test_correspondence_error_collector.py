"""The sequence run's correspondence-error collector: CPU tests on synthetic texel positions.

Correspondence error is the distance between each texel's predicted position and the registered-mesh position of
the spot it is assigned to, per frame (GLOSSARY.md). The collector sees one FrameContext per source frame, whose
masked Gaussians carry the predicted positions ('xyz', metres). It gets the registered-mesh position of every
masked texel from a callable (in the run: the frame's registered mesh interpolated at each texel, see
scripts/match/eval_sequence.py), and returns the 'correspondence_error' section of metrics.json, in mm, per face area.
Run: CUDA_VISIBLE_DEVICES= conda run -n match python -m pytest -q tests/test_correspondence_error_collector.py
"""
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
