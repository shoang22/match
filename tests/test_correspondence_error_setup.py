"""How the sequence run sets up correspondence error (#50): scored per face area where the capture has registered
meshes on disk, a note in metrics.json where it doesn't.

Imports scripts/match/eval_sequence.py, which pulls in the runner (~12 s). CPU; the tiny model needs assets/, and the
Ava-256 tests need TCE049 under data/ava-256.
Run: CUDA_VISIBLE_DEVICES= conda run -n match python -m pytest -q tests/test_correspondence_error_setup.py
"""
import zipfile
from types import SimpleNamespace

import pytest
import torch

from match.sequence_eval import metrics as seq_metrics
from match.sequence_eval.context import FrameContext, SequencePlan
from tce049 import ASSETS, AVA_ROOT, DECODER_DIR, SEGMENT
import eval_sequence_script
import synthetic_capture

if not (ASSETS / 'ava256').is_dir():
    pytest.skip('assets/ not on disk', allow_module_level=True)

import tiny_match  # noqa: E402  (needs assets/)

eval_sequence = eval_sequence_script.load()
needs_ava_data = pytest.mark.skipif(not DECODER_DIR.is_dir(), reason='needs data/ava-256 with capture TCE049')
CAPTURE = DECODER_DIR.parent.name  # 20230807--0839--TCE049


def tce049_capture(root):
    dataset = eval_sequence.data.get_dataset_cls('ava256')(
        root_path=str(root), height=786, width=512, training=None, only_subjects=['TCE049'], segment=SEGMENT,
        head_crop=False, require_verts=False, require_segmentation=False)
    return eval_sequence.single_capture(dataset)


@pytest.fixture
def ava_root_with_registered_meshes(tmp_path):
    """TCE049's decoder data as on disk, plus a registered-mesh archive."""
    decoder = tmp_path / CAPTURE / 'decoder'
    decoder.mkdir(parents=True)
    for entry in DECODER_DIR.iterdir():
        if entry.name != 'kinematic_tracking':
            (decoder / entry.name).symlink_to(entry)
    (decoder / 'kinematic_tracking').mkdir()
    with zipfile.ZipFile(decoder / 'kinematic_tracking/registration_vertices.zip', 'w') as z:
        z.writestr('032885.ply', '')
    return tmp_path


@needs_ava_data
def test_an_ava_capture_without_its_registered_mesh_archive_gets_a_note_naming_the_missing_file():
    capture = tce049_capture(AVA_ROOT)
    archive = DECODER_DIR / 'kinematic_tracking/registration_vertices.zip'
    if archive.exists():
        pytest.skip('TCE049 has its registered meshes on disk')

    collector = eval_sequence.correspondence_collector(capture, model=None)

    assert isinstance(collector, seq_metrics.CorrespondenceErrorNotComputed)
    (note,) = collector.finish().values()
    assert note.startswith('not computed: no registered meshes on disk') and str(archive) in note


@needs_ava_data
def test_an_ava_capture_with_its_registered_mesh_archive_is_scored_per_face_area(ava_root_with_registered_meshes):
    capture = tce049_capture(ava_root_with_registered_meshes)
    model = tiny_match.build()

    collector = eval_sequence.correspondence_collector(capture, model)

    assert isinstance(collector, seq_metrics.CorrespondenceError)
    assert [a.name for a in collector.areas] == ['skin', 'eyes', 'mouth', 'ears']
    assert torch.equal(collector.areas[0].texels, model.texels_in_vertex_group('fitting_region_skin'))


def test_a_capture_of_a_dataset_without_registered_meshes_gets_a_note(tmp_path):
    synthetic = synthetic_capture.write_capture(tmp_path / 'capture', tmp_path / 'masks', nframes=1)
    capture = eval_sequence.single_capture(eval_sequence.data.get_dataset_cls('calibrated')(
        root_path=str(synthetic.root), mask_directory=str(synthetic.mask_dir), height=128, width=83,
        camera_angles=synthetic_capture.AVA_CAMERA_ANGLES, training=None, require_verts=False,
        require_segmentation=False))

    collector = eval_sequence.correspondence_collector(capture, model=None)

    assert collector.finish() == {'correspondence_error': 'not computed: CalibratedSingleCaptureDataset captures have '
                                                          'no registered meshes'}


def frame_with_registered_mesh(model, verts):
    """A FrameContext whose batch carries the registered mesh `verts` (P, 3), in the dataset's coordinates."""
    return FrameContext(runner=None, frame_index=0, frame_id='32885', batch={'verts': verts[None]}, gaussians={},
                        heldout={}, fixed_view_camera=None, output_frame_indices=[0])


def test_each_texel_reads_the_registered_mesh_on_its_own_triangle():
    model = tiny_match.build()
    n_verts = model.template_vertex_group_weights.shape[1]
    positions = eval_sequence.registered_texel_positions(model)
    n_texels = int(model.uv_grid_mask[..., 0].sum())

    # A mesh collapsed to one point puts every texel there; moving the mesh moves every texel by the same amount.
    point = torch.tensor([0.01, -0.02, 0.9])
    assert torch.allclose(positions(frame_with_registered_mesh(model, point.expand(n_verts, 3))),
                          point.expand(n_texels, 3), atol=1e-6)
    verts = 0.1 * torch.randn(n_verts, 3, generator=torch.Generator().manual_seed(0))
    shift = torch.tensor([0.003, 0.0, -0.004])
    moved = positions(frame_with_registered_mesh(model, verts + shift)) - positions(frame_with_registered_mesh(model, verts))
    assert torch.allclose(moved, shift.expand(n_texels, 3), atol=1e-6)


def test_the_run_scores_correspondence_error_with_the_collector_it_is_given():
    plan = SequencePlan(SimpleNamespace(heldout_camera_ids=['402040'], frame_ids=['1', '2']), schedule=[0, 1],
                        fixed_view_camera='402040')
    note = seq_metrics.CorrespondenceErrorNotComputed('no registered meshes')

    collectors = eval_sequence.build_metric_collectors(plan, correspondence=note)

    assert collectors[-1] is note



def test_each_texel_takes_its_registered_triangle_frame_which_turns_with_the_mesh():
    model = tiny_match.build()
    n_verts = model.template_vertex_group_weights.shape[1]
    frames = eval_sequence.registered_texel_frames(model)
    verts = 0.1 * torch.randn(n_verts, 3, generator=torch.Generator().manual_seed(0))
    a = torch.tensor(0.3)
    turn = torch.tensor([[torch.cos(a), -torch.sin(a), 0.0], [torch.sin(a), torch.cos(a), 0.0], [0.0, 0.0, 1.0]])

    f = frames(frame_with_registered_mesh(model, verts))
    turned = frames(frame_with_registered_mesh(model, verts @ turn.T + torch.tensor([0.01, 0.0, 0.0])))

    n_texels = int(model.uv_grid_mask[..., 0].sum())
    assert f.shape == (n_texels, 3, 3)
    assert torch.allclose(f @ f.transpose(1, 2), torch.eye(3).expand(n_texels, 3, 3), atol=1e-4)
    assert torch.allclose(turned, f @ turn.T, atol=1e-4)  # each row (a direction) turns with the mesh
    tri = verts[model.uv_grid_vert_ids_filtered]  # the normal is across the texel's own triangle
    assert torch.allclose((f[:, 2] * (tri[:, 1] - tri[:, 0])).sum(1), torch.zeros(n_texels), atol=1e-5)
    assert torch.allclose((f[:, 2] * (tri[:, 2] - tri[:, 0])).sum(1), torch.zeros(n_texels), atol=1e-5)
