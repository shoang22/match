"""The one-submission Hopper job script (#73), run with stand-ins for conda, the GPU and torchrun."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
JOB = REPO / 'scripts/hopper/train_temporal_match_multiface.sbatch'
CHECK_JOB = REPO / 'scripts/hopper/check_multiface_training_2gpu.sbatch'

# Like Miniforge's bin/activate: sourced without arguments it sees the caller's, and takes at most one (the env name).
ACTIVATE = '''\
if [ $# -gt 1 ]; then echo "ArgumentError: activate does not accept more than one argument" >&2; return 1; fi
conda() { [ "$1 $2" = "activate match" ] && export PATH="$HOME/env/bin:$PATH"; }
if [ "$1" = match ]; then export PATH="$HOME/env/bin:$PATH"; fi
'''


def executable(path, text):
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(text)
  path.chmod(0o755)


@pytest.fixture
def run_job(tmp_path):
  home, checkout = tmp_path / 'home', tmp_path / 'checkout'
  (home / 'miniforge/bin').mkdir(parents=True)
  (home / 'miniforge/bin/activate').write_text(ACTIVATE)
  executable(home / 'env/bin/torchrun', '#!/bin/sh\nprintf "%s\\n" "$@" > "$HOME/torchrun_args"\n')
  # torchrun_args: the last call's arguments, one per line; torchrun_calls: every call's, one call per line
  executable(home / 'env/bin/torchrun',
             '#!/bin/sh\nprintf "%s\\n" "$@" > "$HOME/torchrun_args"\necho "$TORCH_EXTENSIONS_DIR" > "$HOME/extensions_dir"\n'
             'printf "%s\\037" "$@" >> "$HOME/torchrun_calls"\necho >> "$HOME/torchrun_calls"\n'
             'echo "torchrun" >> "$HOME/calls"\n')
  # python: records the calls the job makes before training (e.g. building gsplat's extension), in order with torchrun's
  executable(home / 'env/bin/python', '#!/bin/sh\necho "python $*" >> "$HOME/calls"\n')
  # like the real one: `--query-gpu=compute_cap` answers the card's compute capability
  executable(home / 'env/bin/nvidia-smi', '#!/bin/sh\ncase "$*" in *compute_cap*) echo "${GPU_CAP:-8.0}";; '
             '*) echo "NVIDIA A100-SXM4-80GB";; esac\n')
  # the job scripts run from the checkout's root, where the training job script is
  (checkout / 'scripts/hopper').mkdir(parents=True)
  for script in (JOB, CHECK_JOB):
    if script.exists():
      shutil.copy(script, checkout / 'scripts/hopper' / script.name)

  def run(*args, job=JOB, **extra_env):
    env = {'HOME': str(home), 'HOPPER_OUT': str(tmp_path / 'scratch'), 'PATH': '/usr/bin:/bin', **extra_env}
    result = subprocess.run(['bash', str(job), *args], cwd=checkout, env=env, capture_output=True, text=True)
    args_file = home / 'torchrun_args'
    return result, args_file.read_text().splitlines() if args_file.exists() else None

  return run


@pytest.mark.skipif(shutil.which('bash') is None, reason='needs bash')
def test_the_job_passes_its_arguments_to_training_in_the_match_env(run_job):
  result, torchrun_args = run_job(
      'configs/match/train_temporal_match_multiface_temporal_loss_hopper.gin', '--gin_bindings', "NAME = 'run'")

  assert result.returncode == 0, result.stderr
  assert torchrun_args[-4:] == [
      '--gin_configs', 'configs/match/train_temporal_match_multiface_temporal_loss_hopper.gin',
      '--gin_bindings', "NAME = 'run'"]


@pytest.mark.skipif(shutil.which('bash') is None, reason='needs bash')
def test_the_job_trains_the_hopper_config_by_default(run_job):
  result, torchrun_args = run_job()

  assert result.returncode == 0, result.stderr
  assert torchrun_args[-2:] == ['--gin_configs', 'configs/match/train_temporal_match_multiface_hopper.gin']


@pytest.mark.skipif(shutil.which('bash') is None, reason='needs bash')
def test_the_job_stops_when_the_env_does_not_activate(run_job, tmp_path):
  (tmp_path / 'home/miniforge/bin/activate').write_text('return 1\n')

  result, torchrun_args = run_job()

  assert result.returncode != 0
  assert torchrun_args is None


@pytest.mark.skipif(shutil.which('bash') is None, reason='needs bash')
def test_the_job_records_the_commit_hop_submitted_where_git_is_missing(run_job):
  # Hopper's GPU nodes have no git; `hop submit` passes the commit it checked out as HOPPER_SHA.
  result, _ = run_job(HOPPER_SHA='d4071a1b3961')

  assert result.returncode == 0, result.stderr
  assert 'commit d4071a1b3961 on ' in result.stdout
  assert 'git' not in result.stderr


@pytest.mark.skipif(shutil.which('bash') is None, reason='needs bash')
@pytest.mark.parametrize('gpu_cap', ['8.0', '9.0'], ids=['A100', 'H100'])
def test_the_job_builds_cuda_extensions_for_the_card_it_runs_on(run_job, tmp_path, gpu_cap):
  # gsplat compiles its extension on first use into TORCH_EXTENSIONS_DIR for the card it finds; one built on an A100
  # (sm_80) must not be the one an H100 (sm_90) job loads
  result, _ = run_job(GPU_CAP=gpu_cap)

  assert result.returncode == 0, result.stderr
  extensions_dir = (tmp_path / 'home/extensions_dir').read_text().strip()
  assert extensions_dir.startswith(str(tmp_path / 'home'))
  assert extensions_dir.endswith(f'sm_{gpu_cap.replace(".", "")}')


@pytest.mark.skipif(shutil.which('bash') is None, reason='needs bash')
@pytest.mark.parametrize('gpus', [None, '1', '2'])
def test_the_job_trains_with_one_process_per_gpu_slurm_gave_it(run_job, gpus):
  # data parallel: BATCH_SIZE clips per GPU, so 2 GPUs train on 2 clips per step
  result, torchrun_args = run_job(**({'SLURM_GPUS_ON_NODE': gpus} if gpus else {}))

  assert result.returncode == 0, result.stderr
  assert f'--nproc-per-node={gpus or 1}' in torchrun_args


@pytest.mark.skipif(shutil.which('bash') is None, reason='needs bash')
def test_the_job_builds_gsplat_once_before_its_training_processes_start(run_job, tmp_path):
  # gsplat's first import compiles its extension and deletes the build lock first, so two processes that both find no
  # build would compile into the same folder at once
  result, _ = run_job(SLURM_GPUS_ON_NODE='2')

  assert result.returncode == 0, result.stderr
  calls = (tmp_path / 'home/calls').read_text().splitlines()
  assert calls[-1] == 'torchrun'
  assert [c for c in calls[:-1] if 'gsplat.cuda._backend' in c]


def sbatch_options(path) -> dict:
  return dict(line[len('#SBATCH '):].split('#')[0].strip().split('=', 1)
              for line in Path(path).read_text().splitlines() if line.startswith('#SBATCH --'))


def torchrun_calls(tmp_path) -> list[list[str]]:
  return [line.split('\x1f')[:-1] for line in (tmp_path / 'home/torchrun_calls').read_text().splitlines()]


def gin_bindings(torchrun_args) -> dict:
  return {b.split('=')[0].strip(): b.split('=', 1)[1].strip()
          for b, flag in zip(torchrun_args[1:], torchrun_args) if flag == '--gin_bindings'}


# the 2x2's cells: the temporal one (the trajectory loss cell differs only in the loss) and #86's two attention-off ones
CELLS = ['configs/match/train_temporal_match_multiface_hopper.gin',
         'configs/match/train_match_clips_multiface_temporal_loss_hopper.gin',
         'configs/match/train_match_clips_multiface_hopper.gin']


@pytest.mark.skipif(shutil.which('bash') is None, reason='needs bash')
def test_the_check_job_trains_each_cell_briefly_on_the_runs_gpus_and_setup(run_job, tmp_path):
  # #82: step time, peak GPU memory of training and validation, and host RAM of a full run's setup (2 A100 80GB, all
  # its data, its DataLoader workers, both validation sets), for each cell in turn, before the full runs
  options, run_options = sbatch_options(CHECK_JOB), sbatch_options(JOB)
  result, _ = run_job(job=CHECK_JOB, SLURM_JOB_ID='4400001', SLURM_GPUS_ON_NODE='2')
  calls = torchrun_calls(tmp_path)

  for k in ('--partition', '--qos', '--gres', '--cpus-per-task', '--mem'):
    assert options[k] == run_options[k], k
  assert result.returncode == 0, result.stderr
  assert [call[call.index('--gin_configs') + 1] for call in calls] == CELLS
  assert all('--nproc-per-node=2' in call for call in calls)
  names = [gin_bindings(call)['NAME'] for call in calls]
  assert len(set(names)) == len(CELLS) and all('4400001' in name for name in names)
  for call in calls:
    bindings = gin_bindings(call)
    steps = int(bindings['Options.max_train_steps'])
    assert 3 <= steps <= 10
    assert int(bindings['Options.eval_freq']) == int(bindings['Options.save_freq']) == steps
    assert int(bindings['Options.max_val_steps']) == 1  # per GPU: 2 clips of each validation set
    assert int(bindings['Options.log_freq']) == 1


@pytest.mark.skipif(shutil.which('bash') is None, reason='needs bash')
def test_the_check_job_still_checks_the_other_cells_when_one_fails(run_job, tmp_path):
  # e.g. a cell runs out of GPU memory: the others are still worth the queue wait, and the job still fails
  executable(tmp_path / 'home/env/bin/torchrun', '#!/bin/sh\nprintf "%s\\037" "$@" >> "$HOME/torchrun_calls"\n'
             'echo >> "$HOME/torchrun_calls"\ncase "$*" in *train_temporal_match*) exit 1;; esac\n')

  result, _ = run_job(job=CHECK_JOB, SLURM_JOB_ID='4400003')

  assert result.returncode != 0
  assert len(torchrun_calls(tmp_path)) == len(CELLS)


@pytest.mark.skipif(shutil.which('bash') is None, reason='needs bash')
def test_the_job_trains_when_another_job_links_data_at_the_same_moment(run_job, tmp_path):
  # jobs of one commit share hop's worktree; one that loses the race finds the link made (#83, job 4357197_1)
  executable(tmp_path / 'home/env/bin/ln',
             '#!/bin/sh\n/bin/ln "$@" && echo "ln: failed to create symbolic link: File exists" >&2\nexit 1\n')

  result, torchrun_args = run_job()

  assert result.returncode == 0, result.stderr
  assert torchrun_args is not None
  assert (tmp_path / 'checkout/data').resolve() == tmp_path / 'scratch/data'
