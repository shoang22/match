"""Multiface's dark studio background inside the foreground masks (#76).

Multiface's studio background is near black, and the Sapiens masks (#70) take in some of it: gaps between hair
strands, the hair outline, beside the neck. Every view of the synthetic capture here stands in for that, at the
synthetic images' native 104x160, with every camera's lens set to Ava-256's focal length so that the dataset's zoom
leaves the pixels in place:
    background                       black, outside the mask
    mask                             rows 0-139, columns 12-91
    crown      (rows 0-19)           lit hair, cut off by the top of the image, with a solid black patch at rows
                                     0-11, columns 40-63: hair in deep shadow, at the image border but enclosed by lit
                                     hair inside the image
    left band  (columns 12-26)       solid black inside the mask: studio background the mask took in
    top band   (rows 20-49) and
    right band (columns 77-91)       dark hair: black with a lit strand every 3rd row (top) or column (right)
    face       (rows 50-139, columns 27-76), with a black 8x8 pupil at rows 80-87, columns 40-47
The segmentation labels the crown and both bands Hair, as Sapiens does, and the face Face_Neck.

The dataset is built from config kwargs through MATCH's registry; the image losses and the sequence evaluation's
image metrics are given its samples. CPU-only.
"""
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

if not Path('assets').exists():
    pytest.skip('assets/ is missing; see the worktree section of CLAUDE.md', allow_module_level=True)

import synthetic_multiface as synth  # noqa: E402
import tiny_match  # noqa: E402
from test_multiface_dataset import NOLOSS_CLASSES, build_dataset, noloss_labels  # noqa: E402
from match.sequence_eval.metrics import IMAGE_METRICS  # noqa: E402

pytestmark = pytest.mark.usefixtures('fail_instead_of_hanging')

HAIR_LABEL = 3
MASK_ROWS, MASK_COLS = slice(0, 140), slice(12, 92)
CROWN, SHADOWED_HAIR = (slice(0, 20), slice(12, 92)), (slice(0, 12), slice(40, 64))
BACKGROUND_BAND = (slice(20, 140), slice(12, 27))
TOP_HAIR, RIGHT_HAIR = (slice(20, 50), slice(27, 77)), (slice(20, 140), slice(77, 92))
FACE, PUPIL = (slice(50, 140), slice(27, 77)), (slice(80, 88), slice(40, 48))
FACE_COLOR, STRAND_COLOR = (150, 120, 100), (60, 50, 40)


def dark_studio_view():
    """The image (HxWx3 uint8, linear as Multiface's), mask and segmentation of the view described above."""
    image = np.zeros((synth.NATIVE_HEIGHT, synth.NATIVE_WIDTH, 3), np.uint8)
    image[CROWN] = STRAND_COLOR
    image[SHADOWED_HAIR] = 0
    top = image[TOP_HAIR]
    top[::3] = STRAND_COLOR
    right = image[RIGHT_HAIR]
    right[:, ::3] = STRAND_COLOR
    image[FACE] = FACE_COLOR
    image[PUPIL] = 0
    mask = np.zeros(image.shape[:2], np.uint8)
    mask[MASK_ROWS, MASK_COLS] = 255
    seg = np.zeros(image.shape[:2], np.uint8)
    seg[MASK_ROWS, MASK_COLS] = HAIR_LABEL
    seg[FACE] = synth.FACE_NECK_LABEL
    return image, mask, seg


def inner(region, margin=3):
    """The region without a margin at its edges, where its neighbours' pixels may blend in."""
    rows, cols = region
    return slice(rows.start + margin, rows.stop - margin), slice(cols.start + margin, cols.stop - margin)


@pytest.fixture
def capture(tmp_path):
    """A capture, with segmentations, whose every view is `dark_studio_view`."""
    ava_focal = 1950 / 786 * synth.NATIVE_HEIGHT  # Ava-256's focal length in these images' pixels
    focal_scale = {camera: ava_focal / cam.K[0, 0] for camera, cam in synth.make_rig().items()}
    seg_dir = tmp_path / 'segmentations'
    capture = synth.write_capture(tmp_path / 'multiface', tmp_path / 'masks', sequences={'SEN_first_sentence': 1},
                                  focal_scale=focal_scale, segmentation_dir=seg_dir)
    image, mask, seg = dark_studio_view()
    for sequence, frames in capture.frames.items():
        for frame in frames:
            for camera in capture.cameras:
                name = Path(sequence) / camera / f'{frame}.png'
                Image.fromarray(image).save(capture.root / capture.folder / 'images' / name)
                Image.fromarray(mask).save(capture.mask_dir / capture.folder / name)
                Image.fromarray(seg).save(seg_dir / capture.folder / name)
    capture.segmentation_dir = seg_dir
    return capture


@pytest.fixture
def sample(capture):
    return build_dataset(capture, height=synth.NATIVE_HEIGHT, width=synth.NATIVE_WIDTH, head_crop=False,
                         sapiens_segmentation_directory=str(capture.segmentation_dir), require_segmentation=True,
                         extra_camera_angles=synth.EXTRA_CAMERA_ANGLES)[0]


def views(sample, prefix=''):
    """(segmentation, mask) of every view, as HxW numpy arrays."""
    for view in range(sample[f'{prefix}sg_parts'].shape[0]):
        yield sample[f'{prefix}sg_parts'][view, 0].numpy(), sample[f'{prefix}mask'][view, 0].numpy()


@pytest.mark.parametrize('prefix', ['', 'extra_'])
def test_dark_studio_background_inside_the_mask_is_no_loss_and_out_of_the_mask(sample, prefix):
    for sg, mask in views(sample, prefix):
        band = inner(BACKGROUND_BAND)
        assert np.isin(sg[band], noloss_labels()).all()
        assert (mask[band] == 0).all()


KEPT = ((TOP_HAIR, HAIR_LABEL), (RIGHT_HAIR, HAIR_LABEL), (PUPIL, synth.FACE_NECK_LABEL))


@pytest.mark.parametrize('prefix', ['', 'extra_'])
def test_dark_hair_and_a_dark_pupil_keep_their_labels_and_the_mask(sample, prefix):
    for sg, mask in views(sample, prefix):
        for region, label in KEPT:
            assert (sg[inner(region, margin=2)] == label).all()
            assert (mask[inner(region, margin=2)] == 1).all()


@pytest.mark.parametrize('prefix', ['', 'extra_'])
def test_shadowed_hair_at_the_image_border_keeps_its_label_and_the_mask(sample, prefix):
    """A black patch inside the mask that reaches the image border, but not the background outside the mask, is
    hair the image cuts off, not studio background."""
    for sg, mask in views(sample, prefix):
        assert (sg[inner(SHADOWED_HAIR, margin=2)] == HAIR_LABEL).all()
        assert (mask[inner(SHADOWED_HAIR, margin=2)] == 1).all()


def test_the_image_losses_skip_the_studio_background_and_supervise_the_dark_hair(sample):
    model = tiny_match.build(noloss_masks=NOLOSS_CLASSES)
    batch = {k: sample[k][None] for k in ('image', 'sg_parts')}
    weight = model.get_loss_mask(batch, device='cpu', dtype=torch.float32)[0, :, 0].numpy()  # (V, H, W)
    assert (weight[(slice(None), *inner(BACKGROUND_BAND))] == 0).all()
    for region, _ in KEPT:
        assert (weight[(slice(None), *inner(region, margin=2))] == 1).all()


@pytest.mark.parametrize('metric', ['psnr', 'ssim', 'lpips'])
def test_the_image_metrics_ignore_a_white_render_of_the_studio_background_but_not_of_the_hair(sample, metric):
    """MATCH renders the studio background white, as it has no Gaussians there."""
    real, mask = sample['extra_image'][0].float(), sample['extra_mask'][0].float()
    score = IMAGE_METRICS[metric].fn

    def white_at(region):
        pred = real.clone()
        pred[(slice(None), *region)] = 1.0
        return score(pred, real, mask)

    assert white_at(inner(BACKGROUND_BAND)) == pytest.approx(score(real.clone(), real, mask))
    assert white_at(inner(RIGHT_HAIR, margin=2)) != pytest.approx(score(real.clone(), real, mask))


# --- TEMPEH ---

def scaled(region, scale_y, scale_x, margin=3):
    """`region` of the native view at a sample's size, without a margin at its edges."""
    rows, cols = region
    return (slice(round(rows.start * scale_y) + margin, round(rows.stop * scale_y) - margin),
            slice(round(cols.start * scale_x) + margin, round(cols.stop * scale_x) - margin))


def test_tempehs_multiface_config_reads_the_masks_as_its_stored_predictions_did(capture, tmp_path, monkeypatch):
    """The stored TEMPEH predictions (#71) were made before #76, with the Sapiens masks as they are on disk. Rerunning
    the shipped config must black out the same pixels, so it keeps the studio background inside the masks."""
    from test_tempeh_dataset_registry import REPO_ROOT, dataset_registry, parse_shipped_config
    _, args = parse_shipped_config(REPO_ROOT / 'configs/tempeh/save_predictions_multiface.yml', monkeypatch,
                                   data_dir=str(capture.root), mask_dir=str(capture.mask_dir),
                                   out_dir=str(tmp_path / 'out'))

    (dataset,) = dataset_registry.build_datasets(dataset_registry.dataset_specs_from_args(args))

    sample = dataset[0]
    _, height, width = sample['mask'].shape[-3:]
    band = scaled(BACKGROUND_BAND, height / synth.NATIVE_HEIGHT, width / synth.NATIVE_WIDTH)
    for view in range(sample['mask'].shape[0]):
        assert (sample['mask'][view, 0][band] == 1).all(), view
