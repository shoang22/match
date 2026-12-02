"""The sequence evaluation runs the sliding diagnostic (#53) only when its config asks for it.

Imports scripts/match/eval_sequence.py, which pulls in the runner (~12 s). CPU, no model, no data; the config test
needs assets/ (the config includes the pretrained model's config).
"""
from types import SimpleNamespace

import gin
import pytest

from match.sequence_eval import metrics as seq_metrics
from match.sequence_eval.context import SequencePlan
from match.sequence_eval.flow_check import RaftAccuracyCheck
from match.sequence_eval.sliding import SlidingDiagnostic
from tce049 import ASSETS, HELDOUT_CAMERAS
import eval_sequence_script

eval_sequence = eval_sequence_script.load()
SLIDING_CONFIG = 'configs/match/eval_sequence_sliding_SEN_a_good_morrow.gin'
AREAS = [seq_metrics.TexelRegion(name, None) for name in ['skin', 'eyes', 'mouth', 'ears']]


def plan(heldout_camera_ids, fixed_view_camera):
    sequence = SimpleNamespace(heldout_camera_ids=heldout_camera_ids, frame_ids=['1', '2', '3'])
    return SequencePlan(sequence, schedule=[0, 1, 2], fixed_view_camera=fixed_view_camera)


HELDOUT = plan(['402040', '401905'], '402040')


def diagnostics(collectors):
    return [c for c in collectors if isinstance(c, SlidingDiagnostic)]


@pytest.fixture
def config():
    def parse(path, *bindings):
        gin.clear_config()
        gin.parse_config_files_and_bindings(config_files=[path], bindings=list(bindings), skip_unknown=True)
    yield parse
    gin.clear_config()


def test_the_diagnostic_is_off_by_default():
    assert diagnostics(eval_sequence.build_metric_collectors(HELDOUT, areas=AREAS)) == []


def test_turned_on_it_scores_every_face_area_and_writes_the_texels_into_the_run(tmp_path):
    collectors = eval_sequence.build_metric_collectors(HELDOUT, areas=AREAS, sliding=True, out_dir=tmp_path)

    (diagnostic,) = diagnostics(collectors)
    assert diagnostic.areas == AREAS
    assert diagnostic.out_dir == tmp_path


def test_with_the_raft_accuracy_check_in_the_same_run_the_go_condition_uses_its_measured_error():
    collectors = eval_sequence.build_metric_collectors(HELDOUT, areas=AREAS, raft_check=True, sliding=True)

    (diagnostic,) = diagnostics(collectors)
    (check,) = [c for c in collectors if isinstance(c, RaftAccuracyCheck)]
    assert diagnostic.raft_error == check.gate
    (alone,) = diagnostics(eval_sequence.build_metric_collectors(HELDOUT, areas=AREAS, sliding=True))
    assert alone.raft_error is None


def test_it_needs_heldout_cameras():
    with pytest.raises(ValueError, match='held-out'):
        eval_sequence.build_metric_collectors(plan([], '401875'), areas=AREAS, sliding=True)


@pytest.mark.skipif(not (ASSETS / 'pretrained_models/match/uv_res_1024/config_0.gin').is_file(),
                    reason='assets/ is missing; see the worktree section of CLAUDE.md')
def test_the_tce049_config_runs_the_diagnostic_on_every_frame_of_the_segment_from_the_heldout_cameras(config):
    config(SLIDING_CONFIG)

    assert diagnostics(eval_sequence.build_metric_collectors(HELDOUT, areas=AREAS))
    assert gin.query_parameter('%SEGMENT') == 'SEN_a_good_morrow_to_you_my_boy'
    assert gin.query_parameter('%NFRAMES') == -1
    assert gin.query_parameter('%HELDOUT_CAMERA_IDS') == list(HELDOUT_CAMERAS)
    assert gin.query_parameter('%OUT_DIR') != 'experiments/match/eval_sequence/SEN_a_good_morrow'


@pytest.mark.skipif(not (ASSETS / 'pretrained_models/match/uv_res_1024/config_0.gin').is_file(),
                    reason='assets/ is missing; see the worktree section of CLAUDE.md')
def test_the_stage_2_gate_config_runs_the_whole_diagnostic_and_judges_it_against_rafts_measured_error(config):
    from match.sequence_eval.sliding_3d import Sliding3D

    config('configs/match/eval_sequence_stage2_gate_SEN_a_good_morrow.gin')

    collectors = eval_sequence.build_metric_collectors(HELDOUT, areas=AREAS)
    (diagnostic,) = diagnostics(collectors)
    (check,) = [c for c in collectors if isinstance(c, RaftAccuracyCheck)]
    assert diagnostic.raft_error == check.gate
    assert [c for c in collectors if isinstance(c, Sliding3D)]
    assert gin.query_parameter('%SEGMENT') == 'SEN_a_good_morrow_to_you_my_boy'
    assert gin.query_parameter('%NFRAMES') == -1
    assert gin.query_parameter('%HELDOUT_CAMERA_IDS') == list(HELDOUT_CAMERAS)


@pytest.mark.skipif(not (ASSETS / 'pretrained_models/match/uv_res_1024/config_0.gin').is_file(),
                    reason='assets/ is missing; see the worktree section of CLAUDE.md')
def test_the_stage_2_gate_config_records_the_researchers_judgement_of_no_clear_hotspot_on_tce049(config):
    config('configs/match/eval_sequence_stage2_gate_SEN_a_good_morrow.gin')

    (diagnostic,) = diagnostics(eval_sequence.build_metric_collectors(HELDOUT, areas=AREAS))
    assert diagnostic.clear_hotspot is False
    assert '7333298031' in diagnostic.hotspot_judgement  # the #47 comment with the stage-2 verdict


def test_without_a_judgement_the_hotspot_is_left_to_the_researcher():
    (diagnostic,) = diagnostics(eval_sequence.build_metric_collectors(HELDOUT, areas=AREAS, sliding=True))
    assert diagnostic.clear_hotspot is None and diagnostic.hotspot_judgement is None
