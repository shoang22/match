"""The sequence evaluation runs the sliding diagnostic's 3D view (#55) only when its config asks for it.

Imports scripts/match/eval_sequence.py, which pulls in the runner (~12 s). CPU, no model, no data; the config test
needs assets/ (the config includes the pretrained model's config).
"""
from types import SimpleNamespace

import gin
import pytest

from match.sequence_eval import metrics as seq_metrics
from match.sequence_eval.context import SequencePlan
from match.sequence_eval.sliding_3d import Sliding3D
from tce049 import ASSETS
import eval_sequence_script

eval_sequence = eval_sequence_script.load()
CONFIG = 'configs/match/eval_sequence_sliding_3d_SEN_a_good_morrow.gin'
AREAS = [seq_metrics.TexelRegion(name, None) for name in ['skin', 'eyes', 'mouth', 'ears']]
PLAN = SequencePlan(SimpleNamespace(heldout_camera_ids=['402040'], frame_ids=['1', '2']), schedule=[0, 1],
                    fixed_view_camera='402040')


def views(collectors):
    return [c for c in collectors if isinstance(c, Sliding3D)]


@pytest.fixture
def config():
    def parse(path, *bindings):
        gin.clear_config()
        gin.parse_config_files_and_bindings(config_files=[path], bindings=list(bindings), skip_unknown=True)
    yield parse
    gin.clear_config()


def test_the_3d_view_is_off_by_default():
    assert views(eval_sequence.build_metric_collectors(PLAN, areas=AREAS)) == []


def test_turned_on_it_scores_every_face_area_and_writes_its_maps_into_the_run(tmp_path):
    (view,) = views(eval_sequence.build_metric_collectors(PLAN, areas=AREAS, sliding_3d=True, out_dir=tmp_path))

    assert view.areas == AREAS
    assert view.out_dir == tmp_path


@pytest.mark.skipif(not (ASSETS / 'pretrained_models/match/uv_res_1024/config_0.gin').is_file(),
                    reason='assets/ is missing; see the worktree section of CLAUDE.md')
def test_the_tce049_config_runs_the_3d_view_on_every_frame_of_the_segment(config):
    config(CONFIG)

    assert views(eval_sequence.build_metric_collectors(PLAN, areas=AREAS))
    assert gin.query_parameter('%SEGMENT') == 'SEN_a_good_morrow_to_you_my_boy'
    assert gin.query_parameter('%NFRAMES') == -1
    assert gin.query_parameter('%OUT_DIR') != 'experiments/match/eval_sequence/SEN_a_good_morrow'
