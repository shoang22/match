"""The sequence evaluation runs the RAFT accuracy check (#48) only when its config asks for it.

Imports scripts/match/eval_sequence.py, which pulls in the runner (~12 s). CPU, no model, no data; the config test
needs assets/ (the config includes the pretrained model's config).
"""
from types import SimpleNamespace

import gin
import pytest

from match.sequence_eval import metrics as seq_metrics
from match.sequence_eval.context import SequencePlan
from match.sequence_eval.flow_check import RaftAccuracyCheck
from tce049 import ASSETS, HELDOUT_CAMERAS
import eval_sequence_script

eval_sequence = eval_sequence_script.load()
RAFT_CHECK_CONFIG = 'configs/match/eval_sequence_raft_check_SEN_a_good_morrow.gin'
SKIN = seq_metrics.TexelRegion('skin', None)
AREAS = [seq_metrics.TexelRegion('eyes', None), SKIN, seq_metrics.TexelRegion('mouth', None)]


def plan(heldout_camera_ids, fixed_view_camera):
    sequence = SimpleNamespace(heldout_camera_ids=heldout_camera_ids, frame_ids=['1', '2', '3'])
    return SequencePlan(sequence, schedule=[0, 1, 2], fixed_view_camera=fixed_view_camera)


HELDOUT = plan(['402040', '401905'], '402040')


def raft_checks(collectors):
    return [c for c in collectors if isinstance(c, RaftAccuracyCheck)]


@pytest.fixture
def config():
    def parse(path, *bindings):
        gin.clear_config()
        gin.parse_config_files_and_bindings(config_files=[path], bindings=list(bindings), skip_unknown=True)
    yield parse
    gin.clear_config()


def test_the_check_is_off_by_default():
    assert raft_checks(eval_sequence.build_metric_collectors(HELDOUT, areas=AREAS)) == []


def test_turned_on_it_scores_every_face_area_gated_on_skin_after_the_other_collectors():
    collectors = eval_sequence.build_metric_collectors(HELDOUT, areas=AREAS, raft_check=True)

    (check,) = raft_checks(collectors)
    assert check.areas == AREAS and check.gate_area == 'skin'
    assert check.frame_steps == (1, 2, 3)
    others = [c for c in collectors if not isinstance(c, RaftAccuracyCheck)]
    assert collectors[:len(others)] == others


def test_it_needs_heldout_cameras():
    with pytest.raises(ValueError, match='held-out'):
        eval_sequence.build_metric_collectors(plan([], '401875'), areas=AREAS, raft_check=True)


@pytest.mark.skipif(not (ASSETS / 'pretrained_models/match/uv_res_1024/config_0.gin').is_file(),
                    reason='assets/ is missing; see the worktree section of CLAUDE.md')
def test_the_tce049_config_runs_the_check_on_every_frame_of_the_segment_from_the_heldout_cameras(config):
    config(RAFT_CHECK_CONFIG)

    assert raft_checks(eval_sequence.build_metric_collectors(HELDOUT, areas=AREAS))
    assert gin.query_parameter('%SEGMENT') == 'SEN_a_good_morrow_to_you_my_boy'
    assert gin.query_parameter('%NFRAMES') == -1
    assert gin.query_parameter('%HELDOUT_CAMERA_IDS') == list(HELDOUT_CAMERAS)
    assert gin.query_parameter('%OUT_DIR') != 'experiments/match/eval_sequence/SEN_a_good_morrow'
