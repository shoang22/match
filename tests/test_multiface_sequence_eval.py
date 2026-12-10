"""The sequence evaluation on a Multiface capture (#74): correspondence error against its tracked meshes, held-out
cameras checked on disk, and the capture's frame IDs per second.

Builds a synthetic capture in the Multiface release layout (tests/synthetic_multiface.py) through MATCH's registry
and passes it to scripts/match/eval_sequence.py's functions, as the run does. Imports the script, which pulls in the
runner (~12 s). CPU; needs assets/.
Run: CUDA_VISIBLE_DEVICES= conda run -n match python -m pytest -q tests/test_multiface_sequence_eval.py
"""
from pathlib import Path

import pytest

if not Path('assets').exists():
    pytest.skip('assets/ is missing; see the worktree section of CLAUDE.md', allow_module_level=True)

import eval_sequence_script  # noqa: E402
import synthetic_multiface as synth  # noqa: E402
import tiny_match  # noqa: E402
from match.sequence_eval import metrics as seq_metrics  # noqa: E402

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
