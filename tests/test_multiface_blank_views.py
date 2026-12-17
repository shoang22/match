"""All-black images of the Multiface release are views that saw nothing (#89).

Some release images are all black (#81: 96 of the subset's 76,410). MATCH would read a black input image as a real
view of a black face, and a black target as a face to render black. The `multiface` dataset detects them from the
image itself (Sapiens marks about half of a black image as foreground, so the mask can't tell), and then:
- as an input, zeroes the view's UV map, so MATCH gives it no correspondence;
- as a render target, empties its mask and labels every pixel no-loss, so it is never scored.
Every frame and clip stays in the dataset, with the same cameras.

Seam: the dataset built through MATCH's registry on a synthetic capture (tests/synthetic_multiface.py), with UV maps
where TEMPEH writes them; only indexing is used. CPU-only.
"""
import json
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

if not Path('assets').exists():
    pytest.skip('assets/ is missing; see the worktree section of CLAUDE.md', allow_module_level=True)

import synthetic_multiface as synth  # noqa: E402
from match import data  # noqa: E402

pytestmark = pytest.mark.usefixtures('fail_instead_of_hanging')

HEIGHT, WIDTH = 128, 83  # MATCH's full image (Ava-256's 786x512) at the synthetic images' scale, as TEMPEH writes it
SUBJECT = '6795937'
FRAMES = ['000102', '000105', '000108']  # SEN_first_sentence of the synthetic capture
BLANK_FRAME = FRAMES[1]
BLANK_INPUT = synth.SLOT_CAMERAS[3]
BLANK_TARGET = synth.EXTRA_CAMERAS[0]
# Torso: the class the Multiface dataset labels no-loss pixels with; it is in the training configs' noloss_masks
NOLOSS_LABEL = json.loads(Path('assets/sapiens/segmentation_labels.json').read_text())['Torso']


def write_uv_maps(capture, uv_dir):
    """A UV map that covers the whole image (every channel 255) for every camera and frame, at TEMPEH's paths."""
    full = np.full((HEIGHT, WIDTH, 3), 255, np.uint8)
    for sequence, frames in capture.frames.items():
        for frame in frames:
            frame_dir = Path(uv_dir) / SUBJECT / sequence / frame
            frame_dir.mkdir(parents=True, exist_ok=True)
            for camera in capture.cameras:
                Image.fromarray(full).save(frame_dir / f'uv_cam{camera}.png')


@pytest.fixture
def capture(tmp_path):
    """One sentence of 3 frames whose middle frame has a black image in one input and one extra camera."""
    capture = synth.write_capture(tmp_path / 'multiface', tmp_path / 'masks', subject=SUBJECT,
                                  sequences={'SEN_first_sentence': 3},
                                  black_images=[(BLANK_FRAME, BLANK_INPUT), (BLANK_FRAME, BLANK_TARGET)])
    write_uv_maps(capture, tmp_path / 'uv')
    return capture


def build_dataset(capture, **overrides):
    kwargs = dict(root_path=str(capture.root), mask_directory=str(capture.mask_dir), height=HEIGHT, width=WIDTH,
                  camera_angles=synth.AVA_CAMERA_ANGLES, extra_camera_angles=synth.EXTRA_CAMERA_ANGLES[:1],
                  head_crop=False, training=None, require_segmentation=False,
                  uv_directory=str(capture.root.parent / 'uv'))
    kwargs.update(overrides)
    return data.get_dataset_cls('multiface')(**kwargs)


def views(sample, prefix=''):
    """camera id -> its view index in the sample (inputs, or with prefix 'extra_' the extra cameras)."""
    return {str(c): v for v, c in enumerate(sample[prefix + 'camera'].tolist())}


@pytest.mark.parametrize('remove_studio_background', [True, False])
def test_a_black_input_image_has_its_uv_map_zeroed_and_the_other_inputs_keep_theirs(capture,
                                                                                     remove_studio_background):
    # remove_studio_background=False keeps the mask as on disk (the synthetic disk), so detection can't use the mask
    sample = build_dataset(capture, remove_studio_background=remove_studio_background)[FRAMES.index(BLANK_FRAME)]
    inputs = views(sample)
    uv = sample['uv'].numpy()

    assert (uv[inputs[BLANK_INPUT]] == 0).all()
    lit = [v for c, v in inputs.items() if c != BLANK_INPUT]
    assert all(uv[v].max() == 1 for v in lit)


def test_a_black_input_image_is_not_scored_as_a_target(capture):
    sample = build_dataset(capture, remove_studio_background=False)[FRAMES.index(BLANK_FRAME)]
    v = views(sample)[BLANK_INPUT]

    assert (sample['mask'][v].numpy() == 0).all()
    assert (sample['sg_parts'][v].numpy() == NOLOSS_LABEL).all()


def test_a_black_extra_camera_image_is_not_scored_and_a_lit_one_is(capture):
    dataset = build_dataset(capture, remove_studio_background=False)
    blank = dataset[FRAMES.index(BLANK_FRAME)]
    lit = dataset[0]
    v = views(blank, 'extra_')[BLANK_TARGET]
    assert views(lit, 'extra_') == views(blank, 'extra_')

    assert (blank['extra_mask'][v].numpy() == 0).all()
    assert (blank['extra_sg_parts'][v].numpy() == NOLOSS_LABEL).all()
    assert lit['extra_mask'][v].numpy().any()
    assert not (lit['extra_sg_parts'][v].numpy() == NOLOSS_LABEL).all()


def test_every_frame_stays_in_the_dataset_with_the_same_input_cameras(capture):
    dataset = build_dataset(capture)

    samples = [dataset[i] for i in range(len(dataset))]

    assert [s['frame'] for s in samples] == FRAMES
    assert all(views(s) == views(samples[0]) for s in samples)


def test_a_clip_through_the_black_images_keeps_every_frame_and_its_cameras(capture):
    reference = build_dataset(capture)[0]
    (clip,) = [build_dataset(capture, clip_length=3)[0]]

    assert list(clip['frame']) == FRAMES
    t = FRAMES.index(BLANK_FRAME)
    inputs = views(reference)
    assert [str(c) for c in clip['camera'][t].tolist()] == [str(c) for c in reference['camera'].tolist()]
    assert (clip['uv'][t, inputs[BLANK_INPUT]].numpy() == 0).all()
    assert clip['uv'][t - 1, inputs[BLANK_INPUT]].numpy().max() == 1


# --- the sequence evaluation counts them (match/sequence_eval/frames.py, metrics.BlankViews) ---

def evaluated_frames(capture):
    """Every frame's batch (B=1) as the sequence evaluation loads it, with the extra camera as its held-out camera."""
    from match.sequence_eval.frames import SequenceFrames, single_capture
    sequence = SequenceFrames(single_capture(build_dataset(capture)), heldout_camera_ids=[BLANK_TARGET])
    return list(torch.utils.data.DataLoader(sequence, batch_size=1, num_workers=0))


def test_the_evaluation_scores_every_frame_and_lists_the_blank_inputs_and_heldout_views(capture):
    from match.sequence_eval.metrics import BlankViews
    collector = BlankViews()

    for batch in evaluated_frames(capture):
        collector.add_frame(SimpleNamespace(frame_id=batch['frame'][0], batch=batch))

    assert collector.finish() == {'blank_views': {
        'frames': 3, 'frames_with_blank_inputs': 1,
        'inputs': {BLANK_FRAME: [BLANK_INPUT]}, 'heldout': {BLANK_FRAME: [BLANK_TARGET]}}}


def test_a_dataset_that_does_not_flag_blank_views_gets_none_listed():
    from match.sequence_eval.metrics import BlankViews
    collector = BlankViews()

    collector.add_frame(SimpleNamespace(frame_id='000010', batch={'camera': torch.arange(12)[None]}))

    assert collector.finish() == {'blank_views': {'frames': 1, 'frames_with_blank_inputs': 0, 'inputs': {},
                                                  'heldout': {}}}
