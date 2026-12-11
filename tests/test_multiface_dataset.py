"""The Multiface dataset type (`multiface`, #69).

Every test builds the dataset from config kwargs through MATCH's registry on a synthetic capture in the
Multiface release layout (tests/synthetic_multiface.py), then uses only `len()` and indexing. CPU-only.
"""
import json
import logging
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

if not Path('assets').exists():
    pytest.skip('assets/ is missing; see the worktree section of CLAUDE.md', allow_module_level=True)

import synthetic_multiface as synth  # noqa: E402
from match import data  # noqa: E402
from match.data.ava256_dataset import ava256_linear2srgb  # noqa: E402

pytestmark = pytest.mark.usefixtures('fail_instead_of_hanging')

DATASET_NAME = 'multiface'


def test_registries_resolve_the_name():
    dataset_cls = data.get_dataset_cls(DATASET_NAME)
    loader_cls = data.get_loader_cls(DATASET_NAME)
    assert loader_cls.DATASET_CLS is dataset_cls


HEIGHT, WIDTH = 128, 83          # Ava-256's 786x512, scaled down: the synthetic 104x160 images, scaled by 0.8
CROP_HEIGHT, CROP_WIDTH = 96, 80


def build_dataset(capture, **overrides):
    kwargs = dict(
        root_path=str(capture.root),
        mask_directory=str(capture.mask_dir),
        height=HEIGHT,
        width=WIDTH,
        camera_angles=synth.AVA_CAMERA_ANGLES,
        head_crop=True,
        head_crop_height=CROP_HEIGHT,
        head_crop_width=CROP_WIDTH,
        head_crop_offset_y=0,
        training=None,
        require_segmentation=False,
    )
    kwargs.update(overrides)
    return data.get_dataset_cls(DATASET_NAME)(**kwargs)


@pytest.fixture
def capture(tmp_path):
    return synth.write_capture(tmp_path / 'multiface', tmp_path / 'masks')


def test_length_counts_the_frames_of_the_downloaded_sequences(tmp_path):
    capture = synth.write_capture(tmp_path / 'multiface', tmp_path / 'masks',
                                  sequences={'SEN_first_sentence': 3, 'SEN_second_sentence': 2},
                                  sequences_not_downloaded={'E001_Neutral_Eyes_Open': 4})
    dataset = build_dataset(capture)
    assert len(dataset) == 5
    samples = [dataset[i] for i in range(5)]
    assert [(s['sequence'], s['frame']) for s in samples] == [
        ('SEN_first_sentence', f) for f in capture.frames['SEN_first_sentence']] + [
        ('SEN_second_sentence', f) for f in capture.frames['SEN_second_sentence']]
    assert {s['subject'] for s in samples} == {'6795937'}


def test_a_segment_keeps_only_that_sequences_frames_before_the_frame_stride(tmp_path):
    capture = synth.write_capture(tmp_path / 'multiface', tmp_path / 'masks',
                                  sequences={'SEN_first_sentence': 3, 'SEN_second_sentence': 5})
    dataset = build_dataset(capture, segment='SEN_second_sentence', frame_stride=2)
    samples = [dataset[i] for i in range(len(dataset))]
    assert [(s['sequence'], s['frame']) for s in samples] == [
        ('SEN_second_sentence', f) for f in capture.frames['SEN_second_sentence'][::2]]


def test_a_segment_that_is_not_downloaded_raises_naming_it(capture):
    with pytest.raises(ValueError, match='SEN_not_there'):
        build_dataset(capture, segment='SEN_not_there')


# --- the sample contract ---

from test_calibrated_capture_dataset import SAMPLE_CONTRACT, sample_contract  # noqa: E402

CONTRACT_KWARGS = dict(head_crop=True, head_crop_height=CROP_HEIGHT, head_crop_width=CROP_WIDTH, nframes=1)


def test_a_single_frame_sample_follows_the_ava_sample_contract_with_5741_registered_vertices(capture):
    # SAMPLE_CONTRACT is Ava-256's (checked against real Ava data in test_calibrated_capture_dataset), with
    # verts (5741, 3): no verts_pad_to_n is needed to batch Multiface with Ava-256
    assert sample_contract(build_dataset(capture, **CONTRACT_KWARGS)[0]) == SAMPLE_CONTRACT


def test_without_head_crop_images_are_resized_to_the_configured_size(capture):
    sample = build_dataset(capture, head_crop=False)[0]
    for key, channels in (('image', 3), ('mask', 1), ('sg_parts', 1), ('uv', 3)):
        assert tuple(sample[key].shape) == (12, channels, HEIGHT, WIDTH), key


# --- cameras and geometry ---

from test_calibrated_capture_dataset import project, to_sample_world  # noqa: E402


def test_cameras_fill_the_12_camera_angle_slots_and_the_extra_angles_in_order(capture):
    sample = build_dataset(capture, extra_camera_angles=synth.EXTRA_CAMERA_ANGLES)[0]
    assert sample['camera'].tolist() == [int(c) for c in synth.SLOT_CAMERAS]
    assert sample['extra_camera'].tolist() == [int(c) for c in synth.EXTRA_CAMERAS]


def test_the_head_sits_at_the_origin_of_matchs_world_in_meters(capture):
    sample = build_dataset(capture)[0]
    head = sample['headpose'][:3, 3].double().numpy()
    # frame 0's head is at the subset's median head position, which MATCH's world puts at the origin
    np.testing.assert_allclose(head, 0, atol=1e-6)
    assert float(sample['scene_scale']) == pytest.approx(1e-3)
    np.testing.assert_allclose(to_sample_world(sample, synth.HEAD_CENTER_MM[None])[0], 0, atol=1e-6)


def test_the_head_crop_is_centered_on_the_head(capture):
    sample = build_dataset(capture)[0]
    for view in range(12):
        x, y = project(sample, view, np.zeros((1, 3)))[0]
        assert 0 < x < CROP_WIDTH
        assert y == pytest.approx(CROP_HEIGHT / 2, abs=1.0)  # vertically there is room to center it


def test_registered_vertices_project_inside_the_foreground_mask_in_every_view(capture):
    dataset = build_dataset(capture)
    for idx in range(len(dataset)):
        sample = dataset[idx]
        verts = sample['verts'].double().numpy()
        mask = sample['mask'][:, 0].numpy()
        for view in range(12):
            xy = project(sample, view, verts)
            cols, rows = np.floor(xy).astype(int).T
            assert ((cols >= 0) & (cols < CROP_WIDTH) & (rows >= 0) & (rows < CROP_HEIGHT)).all()
            assert (mask[view, rows, cols] > 0.5).all(), (sample['frame'], view)


# Ava-256's cameras: f = 1937 to 1954 px in its 786-row images, i.e. about 2.48 image heights
AVA_FOCAL_PER_IMAGE_HEIGHT = 1950 / 786


def test_every_camera_is_framed_with_ava_256s_focal_length(capture):
    # Without a head crop, the 128-row image has Ava's focal length in image heights
    sample = build_dataset(capture, head_crop=False)[0]
    fy = sample['fxfycxcy'][:, 1].double().numpy()  # in image heights
    np.testing.assert_allclose(fy, AVA_FOCAL_PER_IMAGE_HEIGHT, rtol=0.01)
    np.testing.assert_allclose(sample['fxfycxcy'][:, 0].double().numpy() * WIDTH / HEIGHT, fy, rtol=0.02)


def head_in_crop(sample, view):
    """Height of the registered mesh and area of the foreground mask in `view`, as fractions of the crop."""
    xy = project(sample, view, sample['verts'].double().numpy())
    mask = sample['mask'][view, 0].numpy()
    return (xy[:, 1].max() - xy[:, 1].min()) / CROP_HEIGHT, (mask > 0.5).mean()


def test_a_longer_lens_frames_the_head_like_the_others(tmp_path):
    camera = synth.SLOT_CAMERAS[0]  # fills slot 0 in both captures
    normal = synth.write_capture(tmp_path / 'normal', tmp_path / 'normal masks')
    zoomed = synth.write_capture(tmp_path / 'zoomed', tmp_path / 'zoomed masks', focal_scale={camera: 1.5})
    reference, long_lens = build_dataset(normal)[0], build_dataset(zoomed)[0]
    assert reference['camera'][0] == long_lens['camera'][0] == int(camera)

    mesh_height, mask_area = head_in_crop(reference, 0)
    long_mesh_height, long_mask_area = head_in_crop(long_lens, 0)
    assert long_mesh_height == pytest.approx(mesh_height, rel=0.02)
    assert long_mask_area == pytest.approx(mask_area, rel=0.15)  # a disk of ~150 px, nearest-neighbour resized
    # image content and intrinsics agree: the mesh still projects inside the mask
    xy = project(long_lens, 0, long_lens['verts'].double().numpy())
    cols, rows = np.floor(xy).astype(int).T
    assert (long_lens['mask'][0, 0].numpy()[rows, cols] > 0.5).all()


# The segmentation classes the pretrained config (uv_res_1024/config_0.gin) and train_match.gin exclude from the
# image losses (`noloss_masks`); the image losses read them from the sample's `sg_parts`
NOLOSS_CLASSES = ['Left_Foot', 'Left_Hand', 'Left_Lower_Arm', 'Left_Lower_Leg', 'Left_Shoe', 'Left_Sock',
                  'Left_Upper_Arm', 'Left_Upper_Leg', 'Lower_Clothing', 'Right_Foot', 'Right_Hand', 'Right_Lower_Arm',
                  'Right_Lower_Leg', 'Right_Shoe', 'Right_Sock', 'Right_Upper_Arm', 'Right_Upper_Leg', 'Torso',
                  'Upper_Clothing']


def noloss_labels():
    with open('assets/sapiens/segmentation_labels.json') as f:
        labels = json.load(f)
    return [labels[name] for name in NOLOSS_CLASSES]


def padding_and_original_pixels(sample, view):
    """Pixels of the zoom's padding (black in all channels) and pixels well inside the original image (the flat
    image color in all channels, so no bilinear blend with the padding)."""
    image = sample['image'][view].numpy()
    padding = (image == 0).all(axis=0)
    original = (np.abs(image - image[:, ~padding].max(axis=1)[:, None, None]) < 1e-6).all(axis=0)
    assert padding.any() and original.any()
    return padding, original


@pytest.mark.parametrize('with_segmentations', [True, False])
def test_the_zooms_padding_is_no_loss_and_the_original_image_keeps_its_segmentation(tmp_path, with_segmentations):
    camera = synth.SLOT_CAMERAS[0]
    seg_dir = tmp_path / 'segmentations' if with_segmentations else None
    capture = synth.write_capture(tmp_path / 'multiface', tmp_path / 'masks', focal_scale={camera: 1.5},
                                  segmentation_dir=seg_dir)
    extra = dict(sapiens_segmentation_directory=str(seg_dir), require_segmentation=True) if with_segmentations else {}
    sample = build_dataset(capture, head_crop=False, **extra)[0]
    assert sample['camera'][0] == int(camera)

    sg = sample['sg_parts'][0, 0].numpy()
    padding, original = padding_and_original_pixels(sample, 0)
    assert np.isin(sg[padding], noloss_labels()).all()
    if with_segmentations:
        assert set(np.unique(sg[original])) == {0, synth.FACE_NECK_LABEL, synth.LEFT_HAND_LABEL}
    else:
        assert (sg[original] == 0).all()


def test_images_get_ava_256s_colour_correction(tmp_path):
    color = (37, 142, 201)
    capture = synth.write_capture(tmp_path / 'multiface', tmp_path / 'masks', color=color)
    image = build_dataset(capture)[0]['image'].numpy()
    expected = ava256_linear2srgb(np.array(color, dtype=np.float32) / 255)
    for channel in range(3):  # the median: the zoom to Ava's focal length pads image borders with black
        np.testing.assert_allclose(np.median(image[:, channel]), expected[channel], atol=1 / 255 + 1e-6)


# --- clip mode ---

def test_a_clip_stacks_frames_at_the_clip_stride_on_a_time_axis(tmp_path):
    capture = synth.write_capture(tmp_path / 'multiface', tmp_path / 'masks',
                                  sequences={'SEN_first_sentence': 5, 'SEN_second_sentence': 2})
    dataset = build_dataset(capture, clip_length=2, clip_stride=2)

    # clips start at the first sentence's frames 0, 1 and 2; the second sentence is too short for one
    assert len(dataset) == 3
    clip = dataset[1]
    frames = capture.frames['SEN_first_sentence']
    assert clip['frame'] == [frames[1], frames[3]]
    assert tuple(clip['image'].shape) == (2, 12, 3, CROP_HEIGHT, CROP_WIDTH)
    assert tuple(clip['verts'].shape) == (2, 5741, 3)


def test_clips_never_cross_from_one_sequence_into_the_next(capture):
    dataset = build_dataset(capture, clip_length=2)
    first, second = capture.frames['SEN_first_sentence'], capture.frames['SEN_second_sentence']
    assert [(dataset[i]['sequence'], dataset[i]['frame']) for i in range(len(dataset))] == [
        ('SEN_first_sentence', first[0:2]), ('SEN_first_sentence', first[1:3]), ('SEN_second_sentence', second)]


def test_every_frame_of_a_clip_uses_the_same_cameras_even_when_one_frame_lacks_one(tmp_path):
    frames = ['000102', '000105']  # the first sentence's first two frames
    capture = synth.write_capture(tmp_path / 'multiface', tmp_path / 'masks', missing_images={(frames[1], '400029')})
    assert capture.frames['SEN_first_sentence'][:2] == frames
    per_frame = build_dataset(capture)
    assert 400029 in per_frame[0]['camera'].tolist()
    assert 400029 not in per_frame[1]['camera'].tolist()

    clip = build_dataset(capture, clip_length=2)[0]
    assert clip['frame'] == frames
    assert clip['camera'][0].tolist() == clip['camera'][1].tolist()
    assert 400029 not in clip['camera'][0].tolist()


def test_clip_mode_requires_frame_stride_1(capture):
    with pytest.raises(ValueError, match='frame_stride'):
        build_dataset(capture, clip_length=2, frame_stride=2)


# --- subject split ---

# A held-out subject and a training subject of #66's subset (configs/data/multiface_subset.json)
HELDOUT_SUBJECT, TRAINING_SUBJECT = '8870559', '6795937'


@pytest.fixture
def two_subjects(tmp_path):
    root, masks = tmp_path / 'multiface', tmp_path / 'masks'
    synth.write_capture(root, masks, subject=TRAINING_SUBJECT, date='20180227')
    return synth.write_capture(root, masks, subject=HELDOUT_SUBJECT, date='20180406')


@pytest.mark.parametrize('training, subjects', [
    (True, {TRAINING_SUBJECT}),
    (False, {HELDOUT_SUBJECT}),
    (None, {TRAINING_SUBJECT, HELDOUT_SUBJECT}),
])
def test_training_drops_the_held_out_subjects_and_validation_keeps_only_them(two_subjects, training, subjects):
    dataset = build_dataset(two_subjects, training=training)
    assert {dataset[i]['subject'] for i in range(len(dataset))} == subjects


def test_the_validation_ids_asset_lists_the_held_out_subjects_of_the_subset():
    with open('assets/multiface/validation_ids.json') as f:
        heldout = json.load(f)
    with open('configs/data/multiface_subset.json') as f:
        subset = json.load(f)
    assert sorted(heldout) == sorted(subset['heldout_subjects'])


def test_the_validation_ids_script_writes_the_held_out_subjects_of_the_subset_for_the_dataset(tmp_path):
    from match.data.multiface_dataset import load_validation_ids
    out = tmp_path / 'multiface' / 'validation_ids.json'

    subprocess.run([sys.executable, 'scripts/data/write_multiface_validation_ids.py', '--out', str(out)], check=True)

    with open('configs/data/multiface_subset.json') as f:
        subset = json.load(f)
    assert sorted(load_validation_ids(str(out))) == sorted(subset['heldout_subjects'])


# --- missing files ---

def test_frame_camera_pairs_missing_an_image_or_a_mask_are_skipped_with_a_warning(tmp_path, caplog):
    first = ['000102', '000105', '000108']  # the first sentence's frames
    capture = synth.write_capture(tmp_path / 'multiface', tmp_path / 'masks',
                                  missing_images={(first[1], '400029')}, missing_masks={(first[2], '400009')})
    assert capture.frames['SEN_first_sentence'] == first
    with caplog.at_level(logging.WARNING):
        dataset = build_dataset(capture)
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any(re.search(r'camera 400029.*missing image.*000105', w) for w in warnings), warnings
    assert any(re.search(r'camera 400009.*missing mask.*000108', w) for w in warnings), warnings

    assert len(dataset) == 5
    assert dataset[1]['frame'] == first[1] and 400029 not in dataset[1]['camera'].tolist()
    assert dataset[2]['frame'] == first[2] and 400009 not in dataset[2]['camera'].tolist()


def test_a_frame_with_too_few_cameras_left_moves_on_to_the_next_frame(tmp_path):
    first = ['000102', '000105', '000108']
    lost = {(first[1], camera) for camera in synth.SLOT_CAMERAS[:4]}  # 11 of 15 cameras left for 12 slots
    capture = synth.write_capture(tmp_path / 'multiface', tmp_path / 'masks', missing_images=lost)
    assert build_dataset(capture)[1]['frame'] == first[2]


def test_building_without_a_mask_directory_raises_a_clear_error(capture):
    with pytest.raises(ValueError, match='mask_directory'):
        build_dataset(capture, mask_directory=None)
