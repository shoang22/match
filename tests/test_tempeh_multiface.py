"""TEMPEH coarse meshes and UV maps for Multiface captures (`multiface`, #71).

Seam: a `multiface` spec as TEMPEH's options give it, turned into datasets and output folders by TEMPEH's dataset
registry; and what MATCH's `multiface` dataset then reads back from those folders. Captures are synthetic
(tests/synthetic_multiface.py). CPU-only:
  conda run -n match python -m pytest tests/test_tempeh_multiface.py
"""
from pathlib import Path

import numpy as np
import pytest

from test_tempeh_dataset_registry import dataset_registry, first_batch, legacy_args  # noqa: E402 (skips without assets/)
import synthetic_multiface as synth  # noqa: E402

pytestmark = pytest.mark.usefixtures('fail_instead_of_hanging')

# TEMPEH's input: the full image at Ava-256's 256x167 for 2048x1334 Multiface images, here the synthetic 160x104
# images at the same scale, with no head crop
TEMPEH_HEIGHT, TEMPEH_WIDTH = 80, 52


def multiface_spec(capture, **overrides):
    """A TEMPEH `--datasets` entry for Multiface captures."""
    spec = dict(type='multiface', root_path=str(capture.root), mask_directory=str(capture.mask_dir),
                camera_angles=synth.AVA_CAMERA_ANGLES, height=TEMPEH_HEIGHT, width=TEMPEH_WIDTH, frame_stride=1)
    spec.update(overrides)
    return spec


@pytest.fixture
def capture(tmp_path):
    return synth.write_capture(tmp_path / 'multiface', tmp_path / 'masks')


def test_a_multiface_capture_is_routed_to_the_multiface_folder_by_subject_sequence_and_frame(capture, tmp_path):
    specs = dataset_registry.dataset_specs_from_args(legacy_args(
        dataset_directory='does/not/exist', datasets=repr([multiface_spec(capture)])))
    batch = first_batch(dataset_registry.build_datasets(specs))

    out_dirs = dataset_registry.sample_output_dirs(batch, specs, tmp_path / 'out')

    first_frame = capture.frames['SEN_first_sentence'][0]
    assert out_dirs == [tmp_path / 'out' / 'multiface' / '6795937' / 'SEN_first_sentence' / first_frame]
    assert tuple(batch['image'].shape[-4:]) == (12, 3, TEMPEH_HEIGHT, TEMPEH_WIDTH)


# --- what MATCH's `multiface` dataset reads back from the routed outputs ---

from PIL import Image  # noqa: E402

from match import data  # noqa: E402
from test_calibrated_capture_dataset import centroid, project  # noqa: E402

# MATCH's full image: Ava-256's 786x512, here the synthetic images scaled by 0.8 (as in test_multiface_dataset)
MATCH_HEIGHT, MATCH_WIDTH = 128, 83


def match_dataset(capture, out_dir):
    """MATCH's `multiface` dataset reading TEMPEH's outputs, full image, no head crop."""
    return data.get_dataset_cls('multiface')(
        root_path=str(capture.root), mask_directory=str(capture.mask_dir), camera_angles=synth.AVA_CAMERA_ANGLES,
        height=MATCH_HEIGHT, width=MATCH_WIDTH, head_crop=False, training=None, require_segmentation=False,
        coarse_mesh_directory=str(out_dir / 'multiface'), uv_directory=str(out_dir / 'multiface'))


def save_like_tempeh(sample, out_dir, points_mm=None, uv_maps=None):
    """Writes one sample's outputs where TEMPEH's save_uvmap_batch writes them: verts.npy, back in the dataset's
    frame, and uv_cam<ID>.png per input view."""
    batch = {k: (v[None] if hasattr(v, 'shape') else [v]) for k, v in sample.items()}
    batch['dataset_idx'] = np.array([0])
    (sample_dir,) = dataset_registry.sample_output_dirs(batch, [dict(type='multiface')], out_dir)
    sample_dir.mkdir(parents=True, exist_ok=True)
    if points_mm is not None:
        np.save(sample_dir / 'verts.npy', dataset_registry.to_dataset_frame(points_mm[None], batch)[0])
    for camera, uv_map in zip(sample['camera'].tolist(), uv_maps or []):
        Image.fromarray(uv_map).save(sample_dir / f'uv_cam{camera}.png')


def test_a_perfect_coarse_mesh_prediction_comes_back_as_the_registered_mesh_in_every_frame(capture, tmp_path):
    (tempeh,) = dataset_registry.build_datasets([multiface_spec(capture)])
    for idx in range(len(tempeh)):
        sample = tempeh[idx]
        # TEMPEH predicts in mm of MATCH's normalized frame; take the registered mesh as the prediction
        save_like_tempeh(sample, tmp_path / 'out', points_mm=sample['verts'].numpy() * 1000)

    match = match_dataset(capture, tmp_path / 'out')
    assert len(match) == len(tempeh) == 5
    for idx in range(len(match)):
        sample = match[idx]
        assert tuple(sample['coarse_verts'].shape) == (5741, 3)
        np.testing.assert_allclose(sample['coarse_verts'].numpy(), sample['verts'].numpy(), atol=1e-6)


def test_tempeh_input_and_matchs_full_image_share_their_normalized_intrinsics(capture):
    (tempeh,) = dataset_registry.build_datasets([multiface_spec(capture)])
    (match_size,) = dataset_registry.build_datasets([multiface_spec(capture, height=MATCH_HEIGHT, width=MATCH_WIDTH)])

    assert tempeh[0]['camera'].tolist() == match_size[0]['camera'].tolist()
    np.testing.assert_allclose(tempeh[0]['fxfycxcy'].numpy(), match_size[0]['fxfycxcy'].numpy(), rtol=1e-6)


def marker_uv_map(sample, view, point, height, width):
    """A UV map as TEMPEH renders it for `view`: in the frame of TEMPEH's input (the sample's normalized
    intrinsics), at height x width, with a 5x5 white marker where `point` (sample world) projects."""
    _, _, h, w = sample['image'].shape
    x, y = project(sample, view, point[None])[0] / [w, h] * [width, height]
    uv_map = np.zeros((height, width, 3), np.uint8)
    col, row = int(x), int(y)
    uv_map[row - 2:row + 3, col - 2:col + 3] = 255
    return uv_map


def test_uv_maps_rendered_in_tempehs_input_frame_line_up_with_matchs_image(capture, tmp_path):
    # TEMPEH renders each UV map with the camera of its input sample, already framed at Ava-256's focal length,
    # at MATCH's full-image size; MATCH must read it in that same frame
    (tempeh,) = dataset_registry.build_datasets([multiface_spec(capture)])
    sample = tempeh[0]
    # a point well away from the principal points (m), so a zoom about them would move its marker by pixels
    point = sample['verts'].double().numpy().mean(axis=0) + [0.05, 0.07, 0.0]
    save_like_tempeh(sample, tmp_path / 'out', points_mm=sample['verts'].numpy() * 1000, uv_maps=[
        marker_uv_map(sample, view, point, MATCH_HEIGHT, MATCH_WIDTH) for view in range(12)])

    match_sample = match_dataset(capture, tmp_path / 'out')[0]
    assert match_sample['camera'].tolist() == sample['camera'].tolist()
    for view in range(12):
        expected = project(match_sample, view, point[None])[0]
        found = centroid(match_sample['uv'][view, 0].numpy())
        np.testing.assert_allclose(found, expected, atol=1.0, err_msg=f'view {view}')


# --- the shipped prediction config for the Multiface subset ---

import json  # noqa: E402

from test_tempeh_dataset_registry import REPO_ROOT, parse_shipped_config  # noqa: E402

CONFIG = 'configs/tempeh/save_predictions_multiface.yml'  # as named in its header
SUBSET = json.loads((REPO_ROOT / 'configs/data/multiface_subset.json').read_text())
AVA_TRAIN_STRIDE1_CONFIG = REPO_ROOT / 'configs/tempeh/save_predictions_train_stride1.yml'
OTHER_CONFIGS = ['save_predictions_train_stride1.yml', 'save_predictions_quickstart.yml',
                 'save_predictions_calibrated.yml', 'save_predictions_background1.yml']


def test_header_comment_gives_the_run_command():
    first_line = (REPO_ROOT / CONFIG).read_text().splitlines()[0]
    assert first_line.startswith('#') and f'condor/run.py {CONFIG}' in first_line


def test_config_runs_the_ava_trained_tempeh_at_the_ava_stride1_configs_cameras_and_sizes(monkeypatch):
    _, args = parse_shipped_config(REPO_ROOT / CONFIG, monkeypatch)
    _, ava_args = parse_shipped_config(AVA_TRAIN_STRIDE1_CONFIG, monkeypatch)
    (spec,) = dataset_registry.dataset_specs_from_args(args)
    (ava_spec,) = dataset_registry.dataset_specs_from_args(ava_args)

    assert spec['type'] == 'multiface'
    assert spec['camera_angles'] == ava_spec['camera_angles'] == SUBSET['camera_angles']
    # TEMPEH's Ava input, the full image at 256x167 (2048x1334 has Ava-256's aspect), no head crop
    assert (spec['height'], spec['width']) == (256, 167)
    assert not spec.get('head_crop', False)
    for name in ['config_filename', 'uv_out_height', 'uv_out_width', 'uv_n_samples']:
        assert getattr(args, name) == getattr(ava_args, name), name
    assert (args.uv_out_height, args.uv_out_width, args.uv_n_samples) == (786, 512, -1)


def test_config_takes_every_frame_of_every_downloaded_sequence(monkeypatch):
    _, args = parse_shipped_config(REPO_ROOT / CONFIG, monkeypatch)
    (spec,) = dataset_registry.dataset_specs_from_args(args)
    assert spec['frame_stride'] == 1
    for name in ['skip_sequences', 'nframes', 'max_captures', 'only_subjects', 'training']:
        assert not spec.get(name), name


def test_config_writes_to_its_own_folder(monkeypatch):
    _, args = parse_shipped_config(REPO_ROOT / CONFIG, monkeypatch)
    out = Path(args.outpath)
    for name in OTHER_CONFIGS:
        _, other_args = parse_shipped_config(REPO_ROOT / 'configs/tempeh' / name, monkeypatch)
        other = Path(other_args.outpath)
        assert out != other and other not in out.parents and out not in other.parents, name


def test_config_predicts_every_frame_of_the_training_and_held_out_subjects_and_skips_excluded_ones(
        tmp_path, monkeypatch):
    training, heldout = '6674443', SUBSET['heldout_subjects'][0]
    captures = {sid: synth.write_capture(tmp_path / 'multiface', tmp_path / 'masks', subject=sid)
                for sid in [training, heldout, *SUBSET['excluded_subjects']]}
    _, args = parse_shipped_config(REPO_ROOT / CONFIG, monkeypatch, data_dir=str(tmp_path / 'multiface'),
                                   mask_dir=str(tmp_path / 'masks'), out_dir=str(tmp_path / 'out'))
    specs = dataset_registry.dataset_specs_from_args(args)

    (dataset,) = dataset_registry.build_datasets(specs)

    assert sorted(c.sid for c in dataset.captures) == sorted([training, heldout])
    assert len(dataset) == sum(len(captures[sid].frames[s]) for sid in (training, heldout)
                               for s in captures[sid].frames) == 10
    batch = first_batch([dataset])
    (out_dir,) = dataset_registry.sample_output_dirs(batch, specs, args.outpath)
    assert out_dir.parents[2] == tmp_path / 'out' / 'multiface'
