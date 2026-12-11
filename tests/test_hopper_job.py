"""The one-submission Hopper job script (#73), run with stand-ins for conda, the GPU and torchrun."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
JOB = REPO / 'scripts/hopper/train_temporal_match_multiface.sbatch'
TIMING_JOB = REPO / 'scripts/hopper/time_multiface_training.sbatch'
PER_FRAME_TIMING_JOB = REPO / 'scripts/hopper/time_match_clips_multiface_training.sbatch'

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
             'printf "%s\\037" "$@" >> "$HOME/torchrun_calls"\necho >> "$HOME/torchrun_calls"\n')
  # like the real one: `--query-gpu=compute_cap` answers the card's compute capability
  executable(home / 'env/bin/nvidia-smi', '#!/bin/sh\ncase "$*" in *compute_cap*) echo "${GPU_CAP:-8.0}";; '
             '*) echo "NVIDIA A100-SXM4-80GB";; esac\n')
  # the job scripts run from the checkout's root, where the training job script is
  (checkout / 'scripts/hopper').mkdir(parents=True)
  for script in (JOB, TIMING_JOB, PER_FRAME_TIMING_JOB):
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


def sbatch_options(path) -> dict:
  return dict(line[len('#SBATCH '):].split('#')[0].strip().split('=', 1)
              for line in Path(path).read_text().splitlines() if line.startswith('#SBATCH --'))


@pytest.mark.skipif(shutil.which('bash') is None, reason='needs bash')
def test_the_timing_job_trains_the_hopper_config_briefly_on_an_h100_into_a_folder_of_its_own(run_job):
  # #82: step time, peak GPU memory of training and validation, and host RAM of the real run's setup (all its data,
  # its DataLoader workers, both validation sets) on one contrib-H100 card
  options = sbatch_options(TIMING_JOB)
  result, torchrun_args = run_job(job=TIMING_JOB, SLURM_JOB_ID='4400001')

  assert (options['--partition'], options['--qos'], options['--gres']) == ('contrib-H100', 'gpu', 'gpu:H100.80gb:1')
  assert options['--mem'] == sbatch_options(JOB)['--mem']
  assert result.returncode == 0, result.stderr
  assert torchrun_args[torchrun_args.index('--gin_configs') + 1] == (
      'configs/match/train_temporal_match_multiface_hopper.gin')
  bindings = {b.split('=')[0].strip(): b.split('=', 1)[1].strip()
              for b, flag in zip(torchrun_args[1:], torchrun_args) if flag == '--gin_bindings'}
  assert bindings['NAME'] == "'timing_multiface_hopper_4400001'"
  steps = int(bindings['Options.max_train_steps'])
  assert 3 <= steps <= 10
  assert int(bindings['Options.eval_freq']) == steps and 1 <= int(bindings['Options.max_val_steps']) <= 2


def torchrun_calls(tmp_path) -> list[list[str]]:
  return [line.split('\x1f')[:-1] for line in (tmp_path / 'home/torchrun_calls').read_text().splitlines()]


def gin_bindings(torchrun_args) -> dict:
  return {b.split('=')[0].strip(): b.split('=', 1)[1].strip()
          for b, flag in zip(torchrun_args[1:], torchrun_args) if flag == '--gin_bindings'}


@pytest.mark.skipif(shutil.which('bash') is None, reason='needs bash')
def test_the_attention_off_timing_job_trains_both_cells_briefly_on_an_h100_like_the_temporal_timing_job(
    run_job, tmp_path):
  # #86: step time and peak GPU memory of the attention-off cells at clip length 40 before their full runs, on the
  # card and with the setup #82's timing job uses for the temporal cells
  options, temporal_options = sbatch_options(PER_FRAME_TIMING_JOB), sbatch_options(TIMING_JOB)
  result, _ = run_job(job=PER_FRAME_TIMING_JOB, SLURM_JOB_ID='4400002')
  calls = torchrun_calls(tmp_path)

  for k in ('--partition', '--qos', '--gres', '--cpus-per-task', '--mem'):
    assert options[k] == temporal_options[k], k
  assert result.returncode == 0, result.stderr
  assert [call[call.index('--gin_configs') + 1] for call in calls] == [
      'configs/match/train_match_clips_multiface_temporal_loss_hopper.gin',
      'configs/match/train_match_clips_multiface_hopper.gin']
  names = [gin_bindings(call)['NAME'] for call in calls]
  assert len(set(names)) == 2 and all('4400002' in name for name in names)
  # the temporal timing job's steps, checkpoint, validation clips and logging
  temporal_bindings = gin_bindings(timing_job_call(run_job))
  for call in calls:
    assert {k: v for k, v in gin_bindings(call).items() if k != 'NAME'} == {
        k: v for k, v in temporal_bindings.items() if k != 'NAME'}


def timing_job_call(run_job) -> list[str]:
  """The torchrun arguments of #82's timing job for the temporal Hopper config."""
  _, torchrun_args = run_job(job=TIMING_JOB, SLURM_JOB_ID='4400001')
  return torchrun_args


@pytest.mark.skipif(shutil.which('bash') is None, reason='needs bash')
def test_the_attention_off_timing_job_still_times_the_second_cell_when_the_first_fails(run_job, tmp_path):
  # e.g. the loss cell runs out of GPU memory: the loss-off cell is still worth its queue wait, and the job still fails
  executable(tmp_path / 'home/env/bin/torchrun', '#!/bin/sh\nprintf "%s\\037" "$@" >> "$HOME/torchrun_calls"\n'
             'echo >> "$HOME/torchrun_calls"\ncase "$*" in *temporal_loss*) exit 1;; esac\n')

  result, _ = run_job(job=PER_FRAME_TIMING_JOB, SLURM_JOB_ID='4400003')

  assert result.returncode != 0
  assert len(torchrun_calls(tmp_path)) == 2
