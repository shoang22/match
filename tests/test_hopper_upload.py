"""The rerunnable uploads to Hopper (#73, #83), run against a local folder through a stand-in ssh.

The stand-in runs ssh's remote command on this machine, so the real rsync copies into a temporary root as it would into
$SCRATCH/match on Hopper.
"""
import shutil
import subprocess
from pathlib import Path

import pytest

from test_hopper_job import executable

pytestmark = pytest.mark.skipif(shutil.which('bash') is None or shutil.which('rsync') is None
                                or shutil.which('git') is None, reason='needs bash, rsync and git')

HOPPER = Path(__file__).resolve().parents[1] / 'scripts/hopper'
TCE049 = 'data/ava-256/20230807--0839--TCE049'
# What the TCE049 sequence evals read: the capture (images and masks of the 12 input and 3 held-out cameras,
# calibration, frame list, registered meshes) and the TEMPEH predictions of each evaluated segment.
TCE049_FILES = [
    f'{TCE049}/decoder/camera_calibration.json',
    f'{TCE049}/decoder/frame_list.csv',
    f'{TCE049}/decoder/image/cam402040.zip',
    f'{TCE049}/decoder/foreground_masks/cam402040.zip',
    f'{TCE049}/decoder/kinematic_tracking/registration_vertices.zip',
    'data/tempeh_predictions/ava-256/seq_SEN_a_good_morrow/ava-256/TCE049/SEN_a_good_morrow_to_you_my_boy/32885/verts.npy',
    'data/tempeh_predictions/ava-256/seq_TCE049/ava-256/TCE049/EXP_jaw001/111971/verts.npy',
]
# ssh [-o option | -l user]... <host> <command>: run <command> here
SSH = '#!/bin/bash\nwhile [ "$1" = -o ] || [ "$1" = -l ]; do shift 2; done\nshift\nexec bash -c "$*"\n'


@pytest.fixture
def checkout(tmp_path):
    """A git checkout with the Hopper scripts, stand-in TCE049 data, and a stand-in ssh first on PATH."""
    checkout = tmp_path / 'checkout'
    (checkout / 'scripts').mkdir(parents=True)
    (checkout / 'scripts/hopper').symlink_to(HOPPER)
    subprocess.run(['git', 'init', '-q', str(checkout)], check=True)
    for i, f in enumerate(TCE049_FILES):
        (checkout / f).parent.mkdir(parents=True, exist_ok=True)
        (checkout / f).write_text(f'contents {i}')
    executable(tmp_path / 'bin/ssh', SSH)
    return checkout


def upload(checkout, script, root):
    env = {'PATH': f'{checkout.parent / "bin"}:/usr/bin:/bin', 'HOME': str(checkout.parent)}
    return subprocess.run(['bash', str(checkout / 'scripts/hopper' / script), 'user@hopper', str(root)],
                          cwd=checkout, env=env, capture_output=True, text=True)


def test_the_tce049_upload_puts_what_the_tce049_evals_read_at_the_same_paths_under_the_root(checkout, tmp_path):
    root = tmp_path / 'scratch/match'

    result = upload(checkout, 'upload_tce049.sh', root)

    assert result.returncode == 0, result.stderr
    for i, f in enumerate(TCE049_FILES):
        assert (root / f).read_text() == f'contents {i}'


def test_the_tce049_upload_sends_the_contents_where_data_is_a_symlink_as_in_a_worktree(checkout, tmp_path):
    main_data = tmp_path / 'main/data'
    shutil.move(checkout / 'data', main_data)
    (checkout / 'data').symlink_to(main_data)
    root = tmp_path / 'scratch/match'

    result = upload(checkout, 'upload_tce049.sh', root)

    assert result.returncode == 0, result.stderr
    assert not (root / 'data').is_symlink()
    assert (root / TCE049_FILES[0]).read_text() == 'contents 0'


def test_rerunning_the_tce049_upload_updates_changed_files_and_deletes_nothing(checkout, tmp_path):
    root = tmp_path / 'scratch/match'
    assert upload(checkout, 'upload_tce049.sh', root).returncode == 0
    (checkout / TCE049_FILES[-1]).write_text('regenerated')
    only_on_hopper = root / 'data/tempeh_predictions/ava-256/seq_TCE049/ava-256/TCE049/EXP_jaw001/other/verts.npy'
    only_on_hopper.parent.mkdir(parents=True)
    only_on_hopper.write_text('kept')

    result = upload(checkout, 'upload_tce049.sh', root)

    assert result.returncode == 0, result.stderr
    assert (root / TCE049_FILES[-1]).read_text() == 'regenerated'
    assert only_on_hopper.read_text() == 'kept'


def test_the_tce049_upload_sends_nothing_when_a_folder_it_needs_is_missing(checkout, tmp_path):
    shutil.rmtree(checkout / 'data/tempeh_predictions/ava-256/seq_TCE049')
    root = tmp_path / 'scratch/match'

    result = upload(checkout, 'upload_tce049.sh', root)

    assert result.returncode != 0
    assert 'seq_TCE049' in result.stderr
    assert not root.exists()


MULTIFACE_DIRS = ['data/sapiens_masks/multiface', 'data/sapiens_segmentations/multiface',
                  'data/tempeh_predictions/multiface/subset_stride1/multiface', 'assets/multiface', 'assets/ava256',
                  'assets/pretrained_models/match/uv_res_1024',
                  'assets/sapiens/checkpoints/torchscript/pretrain/checkpoints/sapiens_1b']
MULTIFACE_FILES = ['assets/sapiens/segmentation_labels.json', 'assets/nersemble/validation_ids.json',
                   'assets/flame/FLAME_2023.pkl', 'assets/flame/head_template_mesh.obj',
                   'assets/flame/landmark_embedding_with_eyes.npy', 'assets/flame/mapping_ava2flame.npz',
                   'assets/flame/vertex_groups.json']


def test_the_multiface_upload_puts_masks_predictions_and_assets_at_the_same_paths_under_the_root(checkout, tmp_path):
    for d in MULTIFACE_DIRS:
        (checkout / d).mkdir(parents=True)
        (checkout / d / 'inside.txt').write_text(d)
    for f in MULTIFACE_FILES:
        (checkout / f).parent.mkdir(parents=True, exist_ok=True)
        (checkout / f).write_text(f)
    root = tmp_path / 'scratch/match'

    result = upload(checkout, 'upload_multiface.sh', root)

    assert result.returncode == 0, result.stderr
    for d in MULTIFACE_DIRS:
        assert (root / d / 'inside.txt').read_text() == d
    for f in MULTIFACE_FILES:
        assert (root / f).read_text() == f
