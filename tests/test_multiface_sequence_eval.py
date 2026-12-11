"""The sequence evaluation on a Multiface capture (#74): correspondence error against its tracked meshes, held-out
cameras checked on disk, and the capture's frame IDs per second.

Builds a synthetic capture in the Multiface release layout (tests/synthetic_multiface.py) through MATCH's registry
and passes it to scripts/match/eval_sequence.py's functions, as the run does. Imports the script, which pulls in the
runner (~12 s). CPU; needs assets/.
Run: CUDA_VISIBLE_DEVICES= conda run -n match python -m pytest -q tests/test_multiface_sequence_eval.py
"""
import json
from pathlib import Path

import gin
import pytest

if not Path('assets').exists():
    pytest.skip('assets/ is missing; see the worktree section of CLAUDE.md', allow_module_level=True)

import eval_sequence_script  # noqa: E402
import synthetic_capture  # noqa: E402
import synthetic_multiface as synth  # noqa: E402
import tiny_match  # noqa: E402
from match.sequence_eval import frames as eval_sequence_frames  # noqa: E402
from match.sequence_eval import metrics as seq_metrics  # noqa: E402
from match.options import Options  # noqa: E402
from match.sequence_eval.frames import HeldOutCameraError  # noqa: E402

eval_sequence = eval_sequence_script.load()


def multiface_capture(capture, **overrides):
    """The one capture of the synthetic Multiface root, built as the eval builds it (registry, then single_capture)."""
    kwargs = dict(root_path=str(capture.root), mask_directory=str(capture.mask_dir), height=128, width=83,
                  camera_angles=synth.AVA_CAMERA_ANGLES, extra_camera_angles=synth.EXTRA_CAMERA_ANGLES,
                  head_crop=False, training=None, require_segmentation=False)
    kwargs.update(overrides)
    return eval_sequence.single_capture(eval_sequence.data.get_dataset_cls('multiface')(**kwargs))


def calibrated_capture(tmp_path):
    """A capture of a dataset type that records no frame rate (tests/synthetic_capture.py, `calibrated`)."""
    synthetic = synthetic_capture.write_capture(tmp_path / 'capture', tmp_path / 'capture_masks', nframes=2)
    dataset = eval_sequence.data.get_dataset_cls('calibrated')(
        root_path=str(synthetic.root), mask_directory=str(synthetic.mask_dir), height=128, width=83,
        camera_angles=synthetic_capture.AVA_CAMERA_ANGLES, training=None, require_verts=False,
        require_segmentation=False)
    return eval_sequence.single_capture(dataset)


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


def test_a_camera_is_on_disk_for_the_frames_it_has_calibration_an_image_and_a_mask_for(tmp_path):
    camera = HELDOUT[0]
    synthetic = synth.write_capture(tmp_path / 'multiface', tmp_path / 'masks', sequences={'SEN_first_sentence': 3},
                                    missing_images=[('000102', camera)], missing_masks=[('000108', camera)])
    capture = multiface_capture(synthetic)
    frames = eval_sequence_frames.frame_ids(capture)

    assert eval_sequence_frames.camera_frames_on_disk(capture, camera, frames) == {'000105'}
    assert eval_sequence_frames.camera_frames_on_disk(capture, HELDOUT[1], frames) == set(frames)
    assert eval_sequence_frames.camera_frames_on_disk(capture, '499999', frames) == set()  # not in KRT


def test_a_heldout_camera_without_calibration_fails_naming_the_calibration(tmp_path):
    capture = multiface_capture(synth.write_capture(tmp_path / 'multiface', tmp_path / 'masks'))

    with pytest.raises(HeldOutCameraError, match='camera 499999: calibration'):
        eval_sequence.check_heldout_cameras(capture, ['499999'], eval_sequence.frame_ids(capture))


# --- capture fps (frame IDs per second) ---

def capture_with_frame_step(tmp_path, frame_step, nframes=4, **overrides):
    """A capture whose frame_list.txt steps its frame IDs by `frame_step` within a sequence."""
    root = tmp_path / f'step{frame_step}'
    synthetic = synth.write_capture(root / 'multiface', root / 'masks', sequences={'SEN_first_sentence': nframes},
                                    frame_step=frame_step)
    return multiface_capture(synthetic, **overrides)


def test_the_eval_reads_a_multiface_captures_frame_ids_per_second_in_proportion_to_its_frame_id_step(tmp_path):
    # The camera rate is fixed, so the frame IDs per second follow how far apart frame_list.txt numbers the frames
    fps = {step: eval_sequence.resolve_capture_fps(capture_with_frame_step(tmp_path, step), configured=None)
           for step in (2, 4, 5)}

    assert fps[4] == 2 * fps[2]
    assert fps[5] * 2 == fps[2] * 5


def test_the_eval_accepts_a_configured_capture_fps_that_agrees_with_the_multiface_frame_list(tmp_path):
    capture = capture_with_frame_step(tmp_path, 2)
    measured = eval_sequence.resolve_capture_fps(capture, configured=None)

    assert eval_sequence.resolve_capture_fps(capture, configured=measured) == measured


def test_the_eval_refuses_a_configured_capture_fps_that_disagrees_with_the_multiface_frame_list(tmp_path):
    # e.g. a config written for captures that number their frames 5 apart, run on one that numbers them 2 apart
    other_step = eval_sequence.resolve_capture_fps(capture_with_frame_step(tmp_path, 5), configured=None)
    capture = capture_with_frame_step(tmp_path, 2)

    with pytest.raises(ValueError, match='capture_fps'):
        eval_sequence.resolve_capture_fps(capture, configured=other_step)


def test_the_eval_reads_frame_ids_per_second_from_the_frame_list_not_the_frame_stride(tmp_path):
    every_frame = eval_sequence.resolve_capture_fps(capture_with_frame_step(tmp_path, 2, nframes=6), configured=None)
    every_other = capture_with_frame_step(tmp_path / 'strided', 2, nframes=6, frame_stride=2)

    assert eval_sequence.resolve_capture_fps(every_other, configured=None) == every_frame


def test_a_capture_type_that_does_not_know_its_frame_rate_needs_the_configured_value(tmp_path):
    capture = calibrated_capture(tmp_path)

    assert eval_sequence.resolve_capture_fps(capture, configured=10) == 10
    with pytest.raises(ValueError, match='capture_fps'):
        eval_sequence.resolve_capture_fps(capture, configured=None)


# --- the eval configs ---

SUBSET = json.loads(Path('configs/data/multiface_subset.json').read_text())
EVALUATION = SUBSET['evaluation']
CONFIG = 'configs/match/eval_sequence_multiface_SEN_a_good_morrow.gin'
# The held-out subjects' evaluation sentence, and a training subject's sentence for the gap between training and
# held-out metrics (#79): config -> subject
HELDOUT_CONFIGS = {
    CONFIG: '8870559',
    'configs/match/eval_sequence_multiface_5372021_SEN_a_good_morrow.gin': '5372021',
    'configs/match/eval_sequence_multiface_002645310_SEN_a_good_morrow.gin': '002645310',
}
TRAINING_CONFIG = 'configs/match/eval_sequence_multiface_002914589_SEN_however_a_boys_lively_eyes_might_rove.gin'
MULTIFACE_CONFIGS = {**HELDOUT_CONFIGS, TRAINING_CONFIG: '002914589'}


def parsed(config):
    """The config's Options, as the run builds them (macros resolved); its other bindings stay queryable until the
    next parse."""
    gin.clear_config()
    gin.parse_config_files_and_bindings(config_files=[config], bindings=[], skip_unknown=True)
    return Options()


@pytest.fixture
def eval_config():
    yield parsed(CONFIG)
    gin.clear_config()


@pytest.fixture(params=sorted(MULTIFACE_CONFIGS))
def multiface_config(request):
    """(config path, its Options)"""
    yield request.param, parsed(request.param)
    gin.clear_config()


def dataset_kwargs(options):
    (params,) = options.val_loader_params
    assert params['cls'] == 'multiface'
    return params['kwargs']['dataset_kwargs']


def test_the_eval_config_evaluates_the_subsets_heldout_sequence_with_pretrained_per_frame_match(eval_config):
    kwargs = dataset_kwargs(eval_config)
    assert kwargs['only_subjects'] == [EVALUATION['subject']] and EVALUATION['subject'] in SUBSET['heldout_subjects']
    assert kwargs['segment'] == EVALUATION['sequence']
    assert gin.query_parameter('%HELDOUT_CAMERA_IDS') == EVALUATION['heldout_cameras']


def test_each_eval_config_scores_every_frame_of_its_subjects_sequence_with_pretrained_per_frame_match(
        multiface_config):
    config, options = multiface_config
    kwargs = dataset_kwargs(options)
    assert kwargs['only_subjects'] == [MULTIFACE_CONFIGS[config]]
    assert kwargs['frame_stride'] == 1 and kwargs['nframes'] == -1
    assert kwargs['segment'] in SUBSET['subjects'][MULTIFACE_CONFIGS[config]]['sequences']
    assert options.load_pretrained_model == 'assets/pretrained_models/match/uv_res_1024'
    assert options.load_pretrained_model_ckpt == 860_000
    assert options.temporal is False


def test_the_heldout_subjects_configs_evaluate_the_evaluation_sentence_of_all_three_heldout_subjects():
    subjects = []
    for config, subject in HELDOUT_CONFIGS.items():
        kwargs = dataset_kwargs(parsed(config))
        assert kwargs['segment'] == EVALUATION['sequence']
        subjects.append(kwargs['only_subjects'][0])
    gin.clear_config()

    assert sorted(subjects) == sorted(SUBSET['heldout_subjects'])


def test_the_training_subjects_config_evaluates_a_sentence_it_trains_on():
    kwargs = dataset_kwargs(parsed(TRAINING_CONFIG))
    gin.clear_config()
    (subject,) = kwargs['only_subjects']

    assert subject in SUBSET['subjects'] and subject not in [*SUBSET['heldout_subjects'], *SUBSET['excluded_subjects']]
    assert kwargs['segment'] not in (EVALUATION['sequence'], SUBSET['validation_sequence'])


def test_each_eval_configs_heldout_cameras_are_its_subjects_three_spare_cameras_and_none_is_an_input_camera(
        multiface_config):
    config, options = multiface_config
    kwargs = dataset_kwargs(options)
    subject = SUBSET['subjects'][MULTIFACE_CONFIGS[config]]
    heldout = gin.query_parameter('%HELDOUT_CAMERA_IDS')  # eval_sequence.heldout_camera_ids

    assert heldout == subject['cameras'][12:]  # the 3 the extra camera angles pick
    assert not set(heldout) & set(subject['cameras'][:12])  # the 12 the camera-angle slots pick
    assert kwargs['camera_angles'] == SUBSET['camera_angles']
    assert kwargs['extra_camera_angles'] == [subject['camera_angles'][c] for c in heldout]


def test_each_eval_config_reads_capture_fps_from_the_data_and_shows_every_frame(multiface_config):
    assert gin.query_parameter('%CAPTURE_FPS') is None  # eval_sequence.capture_fps = %CAPTURE_FPS
    # frame IDs stepping by 3 on the 90-per-second clock, as Multiface's
    frame_ids = [f'{49788 + 3 * i:06d}' for i in range(123)]

    schedule = eval_sequence.seq_outputs.output_frame_schedule(frame_ids, gin.query_parameter('eval_sequence.fps'), 90)

    assert sorted(set(schedule)) == list(range(123))


def test_the_eval_configs_write_to_different_folders():
    out_dirs = set()
    for config in MULTIFACE_CONFIGS:
        parsed(config)
        out_dirs.add(gin.query_parameter('%OUT_DIR'))
    gin.clear_config()

    assert len(out_dirs) == len(MULTIFACE_CONFIGS)


OTHER_EVAL_CONFIGS = sorted(str(p) for p in Path('configs/match').glob('eval_sequence*.gin')
                            if str(p) not in MULTIFACE_CONFIGS)


@pytest.mark.parametrize('config', OTHER_EVAL_CONFIGS)
def test_every_other_eval_config_sets_the_frame_ids_per_second_its_captures_do_not_record(config):
    # eval_sequence.capture_fps has no default: Ava-256 and calibrated captures do not record their frame rate
    gin.clear_config()
    try:
        gin.parse_config_files_and_bindings(config_files=[config], bindings=[], skip_unknown=True)
        value = gin.query_parameter('eval_sequence.capture_fps')
        if str(value).startswith('%'):  # a macro
            value = gin.query_parameter(str(value))
    finally:
        gin.clear_config()

    assert isinstance(value, int) and value > 0
