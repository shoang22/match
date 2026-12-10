"""The sequence evaluation on a Multiface capture (#74): correspondence error against its tracked meshes, held-out
cameras checked on disk, and the capture's frame IDs per second.

Builds a synthetic capture in the Multiface release layout (tests/synthetic_multiface.py) through MATCH's registry
and passes it to scripts/match/eval_sequence.py's functions, as the run does. Imports the script, which pulls in the
runner (~12 s). CPU; needs assets/.
Run: CUDA_VISIBLE_DEVICES= conda run -n match python -m pytest -q tests/test_multiface_sequence_eval.py
"""
from pathlib import Path
from types import SimpleNamespace

import pytest

if not Path('assets').exists():
    pytest.skip('assets/ is missing; see the worktree section of CLAUDE.md', allow_module_level=True)

import eval_sequence_script  # noqa: E402
import synthetic_multiface as synth  # noqa: E402
import tiny_match  # noqa: E402
from match.sequence_eval import metrics as seq_metrics  # noqa: E402
from match.sequence_eval.frames import HeldOutCameraError  # noqa: E402

eval_sequence = eval_sequence_script.load()


def multiface_capture(capture, **overrides):
    """The one capture of the synthetic Multiface root, built as the eval builds it (registry, then single_capture)."""
    kwargs = dict(root_path=str(capture.root), mask_directory=str(capture.mask_dir), height=128, width=83,
                  camera_angles=synth.AVA_CAMERA_ANGLES, extra_camera_angles=synth.EXTRA_CAMERA_ANGLES,
                  head_crop=False, training=None, require_segmentation=False)
    kwargs.update(overrides)
    return eval_sequence.single_capture(eval_sequence.data.get_dataset_cls('multiface')(**kwargs))


def test_a_multiface_capture_with_tracked_meshes_is_scored_per_face_area(tmp_path):
    capture = multiface_capture(synth.write_capture(tmp_path / 'multiface', tmp_path / 'masks'))
    model = tiny_match.build()

    collector = eval_sequence.correspondence_collector(capture, model)

    assert isinstance(collector, seq_metrics.CorrespondenceError)
    assert [a.name for a in collector.areas] == ['skin', 'eyes', 'mouth', 'ears']


def test_a_multiface_capture_missing_a_tracked_mesh_gets_a_note_naming_the_missing_file(tmp_path):
    synthetic = synth.write_capture(tmp_path / 'multiface', tmp_path / 'masks',
                                    sequences={'SEN_first_sentence': 3}, missing_meshes=['000105'])
    capture = multiface_capture(synthetic)

    collector = eval_sequence.correspondence_collector(capture, model=None)

    assert isinstance(collector, seq_metrics.CorrespondenceErrorNotComputed)
    (note,) = collector.finish().values()
    missing = tmp_path / 'multiface' / synthetic.folder / 'tracked_mesh/SEN_first_sentence/000105.bin'
    assert note.startswith('not computed: no registered meshes on disk') and str(missing) in note


# --- held-out cameras ---

HELDOUT = synth.EXTRA_CAMERAS  # the cameras the extra camera angles pick, as in the eval config


def test_complete_heldout_cameras_of_a_multiface_capture_pass_the_check(tmp_path):
    capture = multiface_capture(synth.write_capture(tmp_path / 'multiface', tmp_path / 'masks'))

    eval_sequence.check_heldout_cameras(capture, HELDOUT, eval_sequence.frame_ids(capture))


@pytest.mark.parametrize('missing, asset', [('missing_images', 'image'), ('missing_masks', 'mask')])
def test_a_heldout_camera_missing_a_file_of_a_multiface_capture_fails_naming_camera_asset_and_frame(
        tmp_path, missing, asset):
    camera = HELDOUT[1]
    synthetic = synth.write_capture(tmp_path / 'multiface', tmp_path / 'masks', sequences={'SEN_first_sentence': 3},
                                    **{missing: [('000105', camera)]})
    capture = multiface_capture(synthetic)

    with pytest.raises(HeldOutCameraError) as error:
        eval_sequence.check_heldout_cameras(capture, HELDOUT, eval_sequence.frame_ids(capture))

    (line,) = [line for line in str(error.value).splitlines() if camera in line]
    assert asset in line and '000105' in line
    assert not any(c in str(error.value) for c in HELDOUT if c != camera)


def test_a_heldout_camera_without_calibration_fails_naming_the_calibration(tmp_path):
    capture = multiface_capture(synth.write_capture(tmp_path / 'multiface', tmp_path / 'masks'))

    with pytest.raises(HeldOutCameraError, match='camera 499999: calibration'):
        eval_sequence.check_heldout_cameras(capture, ['499999'], eval_sequence.frame_ids(capture))


# --- capture fps (frame IDs per second) ---

def test_the_eval_reads_a_multiface_captures_frame_ids_per_second_from_its_frame_list(tmp_path):
    # The synthetic frame list steps by 3 within a sequence, as the release's does: 30 fps on a 90 Hz clock
    capture = multiface_capture(synth.write_capture(tmp_path / 'multiface', tmp_path / 'masks'))

    assert eval_sequence.resolve_capture_fps(capture, configured=None) == 90
    assert eval_sequence.resolve_capture_fps(capture, configured=90) == 90


def test_the_eval_refuses_a_configured_capture_fps_that_disagrees_with_the_multiface_frame_list(tmp_path):
    capture = multiface_capture(synth.write_capture(tmp_path / 'multiface', tmp_path / 'masks'))

    with pytest.raises(ValueError, match='capture_fps'):
        eval_sequence.resolve_capture_fps(capture, configured=30)


def test_the_eval_reads_frame_ids_per_second_at_any_frame_stride(tmp_path):
    capture = multiface_capture(synth.write_capture(tmp_path / 'multiface', tmp_path / 'masks',
                                                    sequences={'SEN_first_sentence': 6}), frame_stride=2)

    assert eval_sequence.resolve_capture_fps(capture, configured=None) == 90


def test_a_capture_type_that_does_not_know_its_frame_rate_needs_the_configured_value():
    capture = SimpleNamespace(dir='captures/background 1')

    assert eval_sequence.resolve_capture_fps(capture, configured=10) == 10
    with pytest.raises(ValueError, match='capture_fps'):
        eval_sequence.resolve_capture_fps(capture, configured=None)
