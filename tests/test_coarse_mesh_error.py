"""scripts/tempeh/coarse_mesh_error.py: how far TEMPEH's coarse mesh is from Multiface's registered mesh (#81).

Seam: `frame_errors(capture_dir, prediction_dir)`, one row per frame of a capture's tracked sequences. Captures are
synthetic (tests/synthetic_multiface.py, which writes the release's tracked meshes and head poses); the TEMPEH
predictions are the registered mesh moved by a known amount. CPU-only:
  conda run -n match python -m pytest -q tests/test_coarse_mesh_error.py
"""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

if not Path('assets').exists():
    pytest.skip('needs assets/ (the cleaned vertex mapping)', allow_module_level=True)

import synthetic_multiface as synth  # noqa: E402

spec = importlib.util.spec_from_file_location('coarse_mesh_error', 'scripts/tempeh/coarse_mesh_error.py')
coarse_mesh_error = importlib.util.module_from_spec(spec)
spec.loader.exec_module(coarse_mesh_error)

SUBJECT = '6795937'


def registered_world_mm(capture, sequence, frame_id):
    """The cleaned 5741 registered vertices in world mm, from the files the synthetic capture wrote."""
    capture_dir = capture.root / capture.folder
    verts = np.fromfile(capture_dir / 'tracked_mesh' / sequence / f'{frame_id}.bin', np.float32).reshape(-1, 3)
    verts = verts[np.load(synth.CLEANED_VERT_MAPPING_PATH)].astype(np.float64)
    pose = capture.headposes[frame_id]
    return verts @ pose[:3, :3].T + pose[:3, 3]


def write_predictions(capture, prediction_dir, move):
    """verts.npy per frame, as TEMPEH writes them (<dir>/<subject>/<sequence>/<frame>/verts.npy, world mm)."""
    for sequence, frame_ids in capture.frames.items():
        for frame_id in frame_ids:
            out = Path(prediction_dir) / SUBJECT / sequence / frame_id
            out.mkdir(parents=True, exist_ok=True)
            np.save(out / 'verts.npy', move(registered_world_mm(capture, sequence, frame_id)).astype(np.float32))


@pytest.fixture
def capture(tmp_path):
    return synth.write_capture(tmp_path / 'multiface', tmp_path / 'masks', subject=SUBJECT)


def test_a_coarse_mesh_shifted_by_3_mm_is_3_mm_off_at_every_vertex_and_rigidly_exact(capture, tmp_path):
    write_predictions(capture, tmp_path / 'pred', lambda v: v + [0.0, 3.0, 0.0])

    rows = coarse_mesh_error.frame_errors(capture.root / capture.folder, tmp_path / 'pred')

    assert [(r['sequence'], r['frame']) for r in rows] == [
        (s, f) for s, frames in capture.frames.items() for f in frames]
    for row in rows:
        assert row['subject'] == SUBJECT
        assert row['median_mm'] == pytest.approx(3.0, abs=1e-3)
        assert row['p90_mm'] == pytest.approx(3.0, abs=1e-3)
        assert row['rigid_median_mm'] == pytest.approx(0.0, abs=1e-3)
        assert row['rigid_translation_mm'] == pytest.approx(3.0, abs=1e-3)
        assert row['rigid_rotation_deg'] == pytest.approx(0.0, abs=1e-3)


def test_a_coarse_mesh_turned_5_degrees_about_its_centre_has_a_5_degree_rigid_part_and_no_shape_error(
        capture, tmp_path):
    turn = Rotation.from_euler('x', 5, degrees=True).as_matrix()
    write_predictions(capture, tmp_path / 'pred', lambda v: (v - v.mean(0)) @ turn.T + v.mean(0))

    rows = coarse_mesh_error.frame_errors(capture.root / capture.folder, tmp_path / 'pred')

    for row in rows:
        assert row['rigid_rotation_deg'] == pytest.approx(5.0, abs=1e-3)
        assert row['rigid_translation_mm'] == pytest.approx(0.0, abs=1e-3)
        assert row['rigid_median_mm'] == pytest.approx(0.0, abs=1e-3)
        assert row['median_mm'] > 0.1


def test_frames_without_a_prediction_are_left_out(capture, tmp_path):
    write_predictions(capture, tmp_path / 'pred', lambda v: v)
    sequence, frame_ids = next(iter(capture.frames.items()))
    (tmp_path / 'pred' / SUBJECT / sequence / frame_ids[0] / 'verts.npy').unlink()

    rows = coarse_mesh_error.frame_errors(capture.root / capture.folder, tmp_path / 'pred')

    assert frame_ids[0] not in [r['frame'] for r in rows]
    assert len(rows) == sum(map(len, capture.frames.values())) - 1


def test_the_subject_summary_takes_the_median_over_frames_per_subject_and_per_sequence():
    rows = [dict(subject='A', sequence='s1', frame='1', median_mm=1.0, rigid_translation_mm=0.0),
            dict(subject='A', sequence='s1', frame='2', median_mm=2.0, rigid_translation_mm=4.0),
            dict(subject='A', sequence='s2', frame='3', median_mm=10.0, rigid_translation_mm=8.0),
            dict(subject='B', sequence='s1', frame='1', median_mm=5.0, rigid_translation_mm=1.0)]

    summary = coarse_mesh_error.summarize(rows, by=('subject',))
    per_sequence = coarse_mesh_error.summarize(rows, by=('subject', 'sequence'))

    assert summary == [dict(subject='A', frames=3, median_mm=2.0, rigid_translation_mm=4.0),
                       dict(subject='B', frames=1, median_mm=5.0, rigid_translation_mm=1.0)]
    assert per_sequence[:2] == [dict(subject='A', sequence='s1', frames=2, median_mm=1.5, rigid_translation_mm=2.0),
                                dict(subject='A', sequence='s2', frames=1, median_mm=10.0, rigid_translation_mm=8.0)]
