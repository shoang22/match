"""The sequence evaluation runs the 3D RAFT accuracy check (#64) only when its config asks for it, and the 3D view of
the same run then reports its difference next to the check's error.

Imports scripts/match/eval_sequence.py, which pulls in the runner (~12 s). CPU, no model, no data; the config test
needs assets/ (the config includes the pretrained model's config).
"""
from types import SimpleNamespace

import gin
import pytest

from match.sequence_eval import metrics as seq_metrics
from match.sequence_eval.context import SequencePlan
from match.sequence_eval.flow_check_3d import RaftAccuracyCheck3D
from match.sequence_eval.sliding_3d import Sliding3D
from tce049 import ASSETS
import eval_sequence_script

eval_sequence = eval_sequence_script.load()
CONFIG = 'configs/match/eval_sequence_raft_check_3d_SEN_a_good_morrow.gin'
AREAS = [seq_metrics.TexelRegion(name, None) for name in ['skin', 'eyes', 'mouth', 'ears']]
PLAN = SequencePlan(SimpleNamespace(heldout_camera_ids=['402040'], frame_ids=['1', '2']), schedule=[0, 1],
                    fixed_view_camera='402040')
FLICKER_ONLY = SequencePlan(SimpleNamespace(heldout_camera_ids=[], frame_ids=['1', '2']), schedule=[0, 1],
                            fixed_view_camera='401875')


def of_type(collectors, cls):
    return [c for c in collectors if isinstance(c, cls)]


@pytest.fixture
def config():
    def parse(path, *bindings):
        gin.clear_config()
        gin.parse_config_files_and_bindings(config_files=[path], bindings=list(bindings), skip_unknown=True)
    yield parse
    gin.clear_config()


def test_the_check_is_off_by_default():
    assert of_type(eval_sequence.build_metric_collectors(PLAN, areas=AREAS), RaftAccuracyCheck3D) == []


def test_turned_on_it_scores_every_face_area_at_frame_steps_1_2_and_3_from_the_input_cameras():
    (check,) = of_type(eval_sequence.build_metric_collectors(FLICKER_ONLY, areas=AREAS, raft_check_3d=True,
                                                             capture_fps=30), RaftAccuracyCheck3D)

    assert check.areas == AREAS
    assert check.frame_steps == (1, 2, 3)
    assert check.capture_fps == 30


def test_with_the_3d_view_in_the_same_run_the_view_reads_the_checks_error_after_the_check_has_scored_the_pair():
    collectors = eval_sequence.build_metric_collectors(PLAN, areas=AREAS, raft_check_3d=True, sliding_3d=True)

    (check,), (view,) = of_type(collectors, RaftAccuracyCheck3D), of_type(collectors, Sliding3D)
    assert view.raft_error_3d == check.texel_error
    assert collectors.index(check) < collectors.index(view)
    (alone,) = of_type(eval_sequence.build_metric_collectors(PLAN, areas=AREAS, sliding_3d=True), Sliding3D)
    assert alone.raft_error_3d is None


@pytest.mark.skipif(not (ASSETS / 'pretrained_models/match/uv_res_1024/config_0.gin').is_file(),
                    reason='assets/ is missing; see the worktree section of CLAUDE.md')
def test_the_tce049_config_runs_the_check_and_the_3d_view_on_every_frame_of_the_segment(config):
    config(CONFIG)

    collectors = eval_sequence.build_metric_collectors(PLAN, areas=AREAS)
    (check,), (view,) = of_type(collectors, RaftAccuracyCheck3D), of_type(collectors, Sliding3D)
    assert view.raft_error_3d == check.texel_error
    assert gin.query_parameter('%SEGMENT') == 'SEN_a_good_morrow_to_you_my_boy'
    assert gin.query_parameter('%NFRAMES') == -1
    assert gin.query_parameter('%OUT_DIR') != 'experiments/match/eval_sequence/SEN_a_good_morrow'


@pytest.mark.skipif(not (ASSETS / 'pretrained_models/match/uv_res_1024/config_0.gin').is_file(),
                    reason='assets/ is missing; see the worktree section of CLAUDE.md')
def test_the_tce049_motion_config_runs_the_stage2_diagnostic_and_the_check_on_a_40_frame_window_of_a_segment(config):
    config('configs/match/eval_sequence_motion_TCE049.gin', "SEGMENT = 'EXP_head001'", "FIRST_FRAME = '121058'")

    collectors = eval_sequence.build_metric_collectors(PLAN, areas=AREAS)
    (check,), (view,) = of_type(collectors, RaftAccuracyCheck3D), of_type(collectors, Sliding3D)
    assert view.raft_error_3d == check.texel_error
    assert gin.query_parameter('build_metric_collectors.raft_check') is True
    assert gin.query_parameter('build_metric_collectors.sliding') is True
    assert gin.query_parameter('%NFRAMES') == 40
    assert gin.query_parameter('%FIRST_FRAME') == '121058'


@pytest.mark.skipif(not (ASSETS / 'pretrained_models/match/uv_res_1024/config_0.gin').is_file(),
                    reason='assets/ is missing; see the worktree section of CLAUDE.md')
def test_the_background1_config_runs_the_check_and_the_3d_view_on_every_frame_without_heldout_cameras(config):
    config('configs/match/eval_sequence_raft_check_3d_background1.gin')

    collectors = eval_sequence.build_metric_collectors(FLICKER_ONLY, areas=AREAS)
    (check,), (view,) = of_type(collectors, RaftAccuracyCheck3D), of_type(collectors, Sliding3D)
    assert view.raft_error_3d == check.texel_error
    assert gin.query_parameter('%CAPTURE_ROOT') == 'data/captures/background 1'
    assert gin.query_parameter('%HELDOUT_CAMERA_IDS') == []
    assert gin.query_parameter('%NFRAMES') == -1
    assert gin.query_parameter('%OUT_DIR') == 'experiments/match/eval_sequence/raft_check_3d_background1'
