"""TEMPEH UV maps in the padding of the Multiface zoom (#80).

The `multiface` dataset zooms each camera out to Ava-256's focal length and pads the image with black (#69). TEMPEH
renders its UV maps with the zoomed cameras, so they cover the head where it lies in the padding too. MATCH matches
texels to image patches through the UV map, so in the padding a texel would read the white input background (the
padding is outside the mask) as its colour. The dataset therefore drops the UV map where the camera has no image.

Seam: the dataset built through MATCH's registry on a synthetic capture (tests/synthetic_multiface.py), with UV maps
where TEMPEH writes them; only indexing is used. CPU-only.
"""
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

if not Path('assets').exists():
    pytest.skip('assets/ is missing; see the worktree section of CLAUDE.md', allow_module_level=True)

import synthetic_multiface as synth  # noqa: E402
from match import data  # noqa: E402

pytestmark = pytest.mark.usefixtures('fail_instead_of_hanging')

HEIGHT, WIDTH = 128, 83  # MATCH's full image (Ava-256's 786x512) at the synthetic images' scale, as TEMPEH writes it
SUBJECT = '6795937'
ZOOMED_CAMERA = synth.SLOT_CAMERAS[0]


def write_uv_maps(capture, uv_dir):
    """A UV map that covers the whole image (every channel 255) for every camera and frame, at TEMPEH's paths:
    <uv_dir>/<subject>/<sequence>/<frame>/uv_cam<camera>.png."""
    full = np.full((HEIGHT, WIDTH, 3), 255, np.uint8)
    for sequence, frames in capture.frames.items():
        for frame in frames:
            frame_dir = Path(uv_dir) / SUBJECT / sequence / frame
            frame_dir.mkdir(parents=True, exist_ok=True)
            for camera in capture.cameras:
                Image.fromarray(full).save(frame_dir / f'uv_cam{camera}.png')


@pytest.fixture
def capture_with_uv_maps(tmp_path):
    """A capture whose first slot camera has a 1.5x longer lens, so the zoom pads its image, and full UV maps."""
    capture = synth.write_capture(tmp_path / 'multiface', tmp_path / 'masks', subject=SUBJECT,
                                  focal_scale={ZOOMED_CAMERA: 1.5})
    write_uv_maps(capture, tmp_path / 'uv')
    return capture, tmp_path / 'uv'


def build_dataset(capture, uv_dir, **overrides):
    kwargs = dict(root_path=str(capture.root), mask_directory=str(capture.mask_dir), height=HEIGHT, width=WIDTH,
                  camera_angles=synth.AVA_CAMERA_ANGLES, head_crop=False, training=None, require_segmentation=False,
                  uv_directory=str(uv_dir))
    kwargs.update(overrides)
    return data.get_dataset_cls('multiface')(**kwargs)


def padding_and_image_pixels(sample, view):
    """The zoom's padding (black in every channel) and the pixels well inside the camera's image (the flat image
    colour in every channel, so no blend with the padding)."""
    image = sample['image'][view].numpy()
    padding = (image == 0).all(axis=0)
    inside = (np.abs(image - image[:, ~padding].max(axis=1)[:, None, None]) < 1e-6).all(axis=0)
    assert padding.any() and inside.any()
    return padding, inside


def test_the_uv_map_is_dropped_in_the_zooms_padding_and_kept_in_the_image(capture_with_uv_maps):
    capture, uv_dir = capture_with_uv_maps
    sample = build_dataset(capture, uv_dir)[0]
    assert sample['camera'][0] == int(ZOOMED_CAMERA)

    uv = sample['uv'][0].numpy()
    padding, inside = padding_and_image_pixels(sample, 0)
    assert (uv[:, padding] == 0).all()
    assert (uv[:, inside] == 1).all()


def test_keeping_the_uv_map_in_the_padding_reads_it_as_tempeh_wrote_it(capture_with_uv_maps):
    capture, uv_dir = capture_with_uv_maps
    sample = build_dataset(capture, uv_dir, drop_uv_in_padding=False)[0]
    assert (sample['uv'][0].numpy() == 1).all()
