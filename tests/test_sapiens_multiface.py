"""Tests for scripts/sapiens/segment_multiface.py: foreground masks and Sapiens part segmentations for the
Multiface subset (#70).

The script runs in the `sapiens_lite` env and is not part of the `match` package, so it is loaded by path. The
Sapiens checkpoint is never loaded: the generator takes any segmenter, and the Sapiens segmenter takes any torch
module. Captures are synthetic, in the Multiface release layout (tests/synthetic_multiface.py).
"""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import synthetic_multiface as synth
from fake_sapiens_checkpoint import export_fake_checkpoint

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'sapiens' / 'segment_multiface.py'


def _load_script():
    spec = importlib.util.spec_from_file_location('segment_multiface', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


segment_multiface = _load_script()

# Goliath class indices as Sapiens' segmentation head emits them (assets/sapiens/segmentation_labels.json)
BACKGROUND, FACE_NECK, LEFT_HAND = 0, 2, 5


def write_subset(path, subjects):
    """A subset file like configs/data/multiface_subset.json: subject -> {'sequences': [...], 'cameras': [...]}."""
    path.write_text(json.dumps({'subjects': subjects}))
    return path


class TopHalfBackground:
    """Fake segmenter: Background in the top half of each image, Face_Neck below. Counts the images it sees."""

    def __init__(self):
        self.calls = 0

    def __call__(self, images, zooms=None):
        self.calls += len(images)
        maps = []
        for img in images:
            m = np.full(img.shape[:2], FACE_NECK, dtype=np.int64)
            m[: img.shape[0] // 2] = BACKGROUND
            maps.append(m)
        return maps


@pytest.fixture
def capture(tmp_path):
    return synth.write_capture(tmp_path / 'multiface', tmp_path / 'unused masks',
                               sequences={'SEN_first_sentence': 3, 'SEN_second_sentence': 2})


def generate(capture, tmp_path, subset_subjects, segment, **kwargs):
    subset = write_subset(tmp_path / 'subset.json', subset_subjects)
    return segment_multiface.generate(capture.root, tmp_path / 'masks', tmp_path / 'segmentations', segment,
                                      subset_path=subset, **kwargs)


def test_writes_a_mask_and_a_segmentation_per_subset_image_in_the_image_tree_layout(capture, tmp_path):
    cameras = synth.SLOT_CAMERAS[:3]
    generate(capture, tmp_path, {'6795937': {'sequences': ['SEN_second_sentence'], 'cameras': cameras}},
             TopHalfBackground())

    expected = sorted(f'{capture.folder}/SEN_second_sentence/{c}/{f}.png'
                      for c in cameras for f in capture.frames['SEN_second_sentence'])
    for root in (tmp_path / 'masks', tmp_path / 'segmentations'):
        written = sorted(str(p.relative_to(root)) for p in root.rglob('*.png')
                         if 'contact_sheets' not in p.parts)
        assert written == expected
    name = expected[0]
    mask = Image.open(tmp_path / 'masks' / name)
    seg = Image.open(tmp_path / 'segmentations' / name)
    assert mask.mode == 'L' and seg.mode == 'L'
    assert mask.size == seg.size == (synth.NATIVE_WIDTH, synth.NATIVE_HEIGHT)
    half = synth.NATIVE_HEIGHT // 2
    assert np.all(np.asarray(seg)[:half] == BACKGROUND) and np.all(np.asarray(seg)[half:] == FACE_NECK)
    assert np.all(np.asarray(mask)[:half] == 0) and np.all(np.asarray(mask)[half:] == 255)


def test_a_rerun_segments_only_the_images_whose_mask_or_segmentation_is_missing(capture, tmp_path):
    subjects = {'6795937': {'sequences': ['SEN_first_sentence'], 'cameras': synth.SLOT_CAMERAS[:2]}}
    generate(capture, tmp_path, subjects, TopHalfBackground())
    frame = capture.frames['SEN_first_sentence'][1]
    rel = Path(capture.folder) / 'SEN_first_sentence' / synth.SLOT_CAMERAS[1] / f'{frame}.png'
    (tmp_path / 'segmentations' / rel).unlink()

    rerun = TopHalfBackground()
    generate(capture, tmp_path, subjects, rerun)

    assert rerun.calls == 1
    assert (tmp_path / 'segmentations' / rel).is_file()

    again = TopHalfBackground()
    generate(capture, tmp_path, subjects, again)
    assert again.calls == 0


def outputs(root, folder):
    return sorted(p for p in (root / folder).rglob('*.png')) if (root / folder).exists() else []


def test_a_subject_with_a_missing_image_is_skipped_whole_and_reported(tmp_path):
    cameras = synth.SLOT_CAMERAS[:2]
    complete = synth.write_capture(tmp_path / 'multiface', tmp_path / 'unused masks')
    frame_not_downloaded = '000102'
    downloading = synth.write_capture(tmp_path / 'multiface', tmp_path / 'unused masks', subject='6674443',
                                      date='20180226', missing_images=[(frame_not_downloaded, cameras[1])])
    selection = {'sequences': ['SEN_first_sentence'], 'cameras': cameras}

    results = generate(complete, tmp_path, {'6795937': selection, '6674443': selection}, TopHalfBackground())

    assert outputs(tmp_path / 'masks', downloading.folder) == []
    assert outputs(tmp_path / 'segmentations', downloading.folder) == []
    assert results['6674443'].missing == [
        downloading.root / downloading.folder / 'images' / 'SEN_first_sentence' / cameras[1] /
        f'{frame_not_downloaded}.png']
    assert results['6674443'].segmented == 0
    assert results['6795937'].missing == []
    assert results['6795937'].segmented == 2 * 3
    assert len(outputs(tmp_path / 'masks', complete.folder)) == 2 * 3


def test_only_the_chosen_subjects_are_processed(tmp_path):
    selection = {'sequences': ['SEN_first_sentence'], 'cameras': synth.SLOT_CAMERAS[:1]}
    chosen = synth.write_capture(tmp_path / 'multiface', tmp_path / 'unused masks')
    other = synth.write_capture(tmp_path / 'multiface', tmp_path / 'unused masks', subject='6674443',
                                date='20180226')

    results = generate(chosen, tmp_path, {'6795937': selection, '6674443': selection}, TopHalfBackground(),
                       subjects=['6795937'])

    assert list(results) == ['6795937']
    assert len(outputs(tmp_path / 'masks', chosen.folder)) == 3
    assert outputs(tmp_path / 'masks', other.folder) == []


def test_a_finished_subject_gets_contact_sheets_of_one_frame_across_its_cameras(tmp_path):
    cameras = synth.SLOT_CAMERAS[:4]
    capture = synth.write_capture(tmp_path / 'multiface', tmp_path / 'unused masks')
    downloading = synth.write_capture(tmp_path / 'multiface', tmp_path / 'unused masks', subject='6674443',
                                      date='20180226', missing_images=[('000102', cameras[0])])
    selection = {'sequences': ['SEN_first_sentence'], 'cameras': cameras}

    results = generate(capture, tmp_path, {'6795937': selection, '6674443': selection}, TopHalfBackground())

    assert not (tmp_path / 'masks' / 'contact_sheets' / f'{downloading.folder}.png').exists()
    mask_sheet = tmp_path / 'masks' / 'contact_sheets' / f'{capture.folder}.png'
    assert results['6795937'].contact_sheets == [mask_sheet,
                                                 tmp_path / 'segmentations' / 'contact_sheets' / f'{capture.folder}.png']
    for path in results['6795937'].contact_sheets:
        sheet = np.asarray(Image.open(path).convert('RGB')).astype(int)
        # 4 cameras: a 2 x 2 grid of tiles with the images' aspect ratio
        th, tw = sheet.shape[0] // 2, sheet.shape[1] // 2
        assert tw / th == pytest.approx(synth.NATIVE_WIDTH / synth.NATIVE_HEIGHT, rel=0.05)
        for r in range(2):
            for c in range(2):
                tile = sheet[r * th:(r + 1) * th, c * tw:(c + 1) * tw]
                background = tile[th // 8: 3 * th // 8, tw // 4: 3 * tw // 4]  # top half: Background
                face = tile[5 * th // 8: 7 * th // 8, tw // 4: 3 * tw // 4]     # bottom half: Face_Neck
                # the source image is flat, so any difference comes from the overlay
                assert np.abs(face.mean(axis=(0, 1)) - background.mean(axis=(0, 1))).sum() > 30


def test_cli_segments_the_subset_with_a_checkpoint_including_a_last_batch_of_one(capture, tmp_path):
    checkpoint = tmp_path / 'fake seg.pt2'
    export_fake_checkpoint(checkpoint)  # batch dimension 2..32, as the real .pt2's
    camera = synth.SLOT_CAMERAS[0]
    subset = write_subset(tmp_path / 'subset.json',
                          {'6795937': {'sequences': ['SEN_first_sentence'], 'cameras': [camera]}})

    subprocess.run([sys.executable, str(SCRIPT), str(capture.root), str(tmp_path / 'masks'),
                    str(tmp_path / 'segmentations'), '--subset', str(subset), '--checkpoint', str(checkpoint),
                    '--device', 'cpu', '--dtype', 'float32', '--shape', '64', '48', '--batch-size', '2'],
                   check=True)

    for frame in capture.frames['SEN_first_sentence']:  # 3 frames in batches of 2
        rel = Path(capture.folder) / 'SEN_first_sentence' / camera / f'{frame}.png'
        assert Image.open(tmp_path / 'segmentations' / rel).size == (synth.NATIVE_WIDTH, synth.NATIVE_HEIGHT)
        assert (tmp_path / 'masks' / rel).is_file()


def condor_command(config):
    """The shell command `condor/run.py <config>` runs."""
    import gin
    from condor.condor_parameters import CondorParameters
    # Registers join_strings, as condor/gin_helpers.py does for condor/run.py. Only one of the two may be imported
    # in a test session (gin rejects an ambiguous name), and other tests import this one.
    from match.utils import gin_util  # noqa: F401

    gin.clear_config()
    try:
        gin.parse_config_files_and_bindings(config_files=[config], bindings=None, skip_unknown=True)
        return CondorParameters().cmd
    finally:
        gin.clear_config()


def test_the_shipped_config_segments_the_whole_subset_in_the_sapiens_env_outside_the_download():
    import shlex

    words = shlex.split(condor_command('configs/sapiens/segment_multiface.gin'))

    assert words[:5] == ['conda', 'run', '--no-capture-output', '-n', 'sapiens_lite']
    script = words.index('scripts/sapiens/segment_multiface.py')
    args = segment_multiface.parse_args(words[script + 1:])
    assert args.data_dir == Path('data/multiface')
    assert args.subset == Path('configs/data/multiface_subset.json')
    assert args.subjects is None
    # the download's folders are left as the release has them
    for output in (args.mask_dir, args.segmentation_dir):
        assert not output.is_relative_to(args.data_dir)
    assert args.mask_dir != args.segmentation_dir


def test_the_shipped_config_writes_the_masks_where_tempehs_multiface_config_reads_them():
    import shlex
    from omegaconf import OmegaConf

    words = shlex.split(condor_command('configs/sapiens/segment_multiface.gin'))
    args = segment_multiface.parse_args(words[words.index('scripts/sapiens/segment_multiface.py') + 1:])
    tempeh = OmegaConf.load('configs/tempeh/save_predictions_multiface.yml')

    assert args.mask_dir == Path(tempeh.mask_dir)
    assert args.data_dir == Path(tempeh.data_dir)


HAIR = 3


class RedIsHairModel:
    """Stand-in for the Sapiens segmentation module: takes a normalized RGB batch (B, 3, H, W) and returns class
    logits at quarter resolution, Hair where the red channel is above the Sapiens mean, Background elsewhere."""

    def __init__(self):
        self.inputs = []

    def __call__(self, x):
        import torch
        import torch.nn.functional as F

        self.inputs.append(x.float().clone())
        red = F.avg_pool2d(x[:, :1].float(), 4)
        logits = torch.zeros(x.shape[0], 28, *red.shape[2:])
        logits[:, HAIR] = red[:, 0]
        return logits.to(x.dtype)


def test_images_get_ava_256s_preprocessing_gamma_2_2_and_a_squash_to_the_model_input():
    # Ava-256's segmentations (third_party/sapiens/lite/demo/vis_seg_ava.py) were made from its linear images with
    # a gamma of 2.2, resized to the model input without keeping the aspect ratio
    import torch

    model = RedIsHairModel()
    segment = segment_multiface.AvaSegmenter(model, input_shape=(64, 48), device='cpu', dtype=torch.float32)
    linear = np.full((60, 30, 3), 64, dtype=np.uint8)

    segment([linear])

    (x,) = model.inputs
    assert tuple(x.shape[1:]) == (3, 64, 48)
    pixels = x[0] * torch.tensor(segment.STD).view(3, 1, 1) + torch.tensor(segment.MEAN).view(3, 1, 1)
    # 255 * (64 / 255) ** (1 / 2.2) = 136.04, truncated as by Ava's lookup table; no padding anywhere
    np.testing.assert_allclose(pixels.numpy(), 136, atol=1e-3)


def test_class_maps_come_back_at_the_raw_image_size():
    import torch

    segment = segment_multiface.AvaSegmenter(RedIsHairModel(), input_shape=(64, 48), device='cpu',
                                             dtype=torch.float32)
    h, w = 90, 59
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, : w // 2] = (200, 20, 20)  # red after the gamma -> Hair
    img[:, w // 2:] = (20, 20, 200)

    (class_map,) = segment([img])

    assert class_map.shape == (h, w)
    assert np.all(class_map[:, : w // 2 - 3] == HAIR)
    assert np.all(class_map[:, w // 2 + 3:] == BACKGROUND)


def test_a_zoomed_camera_is_segmented_in_ava_framing_and_its_labels_come_back_in_raw_framing():
    # Multiface's long lenses frame the head 1.5x larger than Ava-256's; segmented that way, Sapiens labels
    # patches of face as arms, legs and shoes. The image is zoomed out about the principal point as the dataset
    # does, segmented, and the labels are mapped back onto the raw image.
    import torch

    model = RedIsHairModel()
    segment = segment_multiface.AvaSegmenter(model, input_shape=(128, 96), device='cpu', dtype=torch.float32)
    h, w = 160, 120
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = (20, 20, 200)
    img[50:110, 30:90] = (200, 20, 20)  # red square about the principal point -> Hair

    (class_map,) = segment([img], zooms=[(0.5, 60.0, 80.0)])

    (x,) = model.inputs
    pixels = (x[0] * torch.tensor(segment.STD).view(3, 1, 1) + torch.tensor(segment.MEAN).view(3, 1, 1)).numpy()
    # in the model's 128x96 input the image fills the middle half (rows 32-96, cols 24-72), padded with black
    assert np.allclose(pixels[:, :28], 0, atol=1e-3) and np.allclose(pixels[:, :, :20], 0, atol=1e-3)
    assert (pixels[:, 36:92, 28:68].max(axis=0) > 50).all()
    assert class_map.shape == (h, w)
    assert np.all(class_map[62:98, 42:78] == HAIR)
    assert np.all(class_map[5:30, 5:115] == BACKGROUND)
    assert np.all(class_map[130:155, 5:115] == BACKGROUND)


def test_each_camera_is_zoomed_to_ava_256s_focal_length_about_its_principal_point(capture, tmp_path):
    cameras = synth.SLOT_CAMERAS[:3]

    class RecordsZooms(TopHalfBackground):
        def __init__(self):
            super().__init__()
            self.zooms = []

        def __call__(self, images, zooms=None):
            self.zooms += zooms
            return super().__call__(images)

    segment = RecordsZooms()
    generate(capture, tmp_path, {'6795937': {'sequences': ['SEN_second_sentence'], 'cameras': cameras}}, segment,
             batch_size=1)

    ava_focal_per_image_height = segment_multiface.ava_framing.AVA_FOCAL_PER_IMAGE_HEIGHT  # the dataset's, too
    expected = []
    for _ in capture.frames['SEN_second_sentence']:
        for camera in cameras:
            K = capture.cameras[camera].K
            focal = (K[0, 0] + K[1, 1]) / 2
            expected.append((ava_focal_per_image_height * synth.NATIVE_HEIGHT / focal, K[0, 2], K[1, 2]))
    np.testing.assert_allclose(np.array(segment.zooms), np.array(expected), rtol=1e-6)


def test_the_multiface_dataset_reads_the_masks_and_segmentations(capture, tmp_path):
    if not Path('assets').exists():
        pytest.skip('assets/ is missing; see the worktree section of CLAUDE.md')
    from test_multiface_dataset import build_dataset

    cameras = list(synth.CAMERA_ANGLES_DEG)
    generate(capture, tmp_path, {'6795937': {'sequences': list(capture.frames), 'cameras': cameras}},
             TopHalfBackground())

    dataset = build_dataset(capture, mask_directory=str(tmp_path / 'masks'), head_crop=False,
                            sapiens_segmentation_directory=str(tmp_path / 'segmentations'),
                            require_segmentation=True)
    assert len(dataset) == 5
    sample = dataset[4]
    torso = 21  # the label of the zoom's padding
    for view in range(len(sample['camera'])):
        sg = sample['sg_parts'][view, 0].numpy()
        mask = sample['mask'][view, 0].numpy()
        assert {BACKGROUND, FACE_NECK} <= set(np.unique(sg)) <= {BACKGROUND, FACE_NECK, torso}
        np.testing.assert_array_equal(mask > 0.5, sg == FACE_NECK)
